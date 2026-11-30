#include "io/MPIIOEngine.hpp"
#include "partitioning/RowPartitioner.hpp"
#include "filters/Kernel.hpp"
#include "utils/MemoryMonitor.hpp"
#include <omp.h>
#include <fstream>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace pixelscale {

#pragma pack(push, 1)
struct PSRawHeader {
    char magic[4]; // "PSRW"
    int32_t width;
    int32_t height;
    int32_t channels;
};
#pragma pack(pop)

static inline uint8_t clamp_u8(float val) {
    return static_cast<uint8_t>(std::clamp(std::round(val), 0.0f, 255.0f));
}

void MPIIOEngine::write_psraw(const std::string& filepath, const ImageBuffer& img) {
    std::ofstream out(filepath, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open file for writing PSRaw: " + filepath);
    PSRawHeader hdr{{'P', 'S', 'R', 'W'}, img.width, img.height, img.channels};
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(PSRawHeader));
    out.write(reinterpret_cast<const char*>(img.raw_ptr()), img.total_bytes());
}

ImageBuffer MPIIOEngine::read_psraw_sequential(const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open PSRaw file: " + filepath);
    PSRawHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(PSRawHeader));
    if (std::strncmp(hdr.magic, "PSRW", 4) != 0) {
        throw std::runtime_error("Invalid PSRaw magic header in: " + filepath);
    }
    ImageBuffer img(hdr.width, hdr.height, hdr.channels);
    in.read(reinterpret_cast<char*>(img.raw_ptr()), img.total_bytes());
    return img;
}

MPIIOReport MPIIOEngine::process_sobel_parallel_io(const std::string& input_psraw,
                                                  const std::string& output_psraw,
                                                  BorderMode border,
                                                  int num_omp_threads) {
    int rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    omp_set_num_threads(std::max(1, num_omp_threads));

    MPIIOReport report;
    PSRawHeader hdr{};

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    // 1. Collective Parallel File Open (Input)
    MPI_File fh_in = MPI_FILE_NULL;
    int rc = MPI_File_open(MPI_COMM_WORLD, const_cast<char*>(input_psraw.c_str()),
                           MPI_MODE_RDONLY, MPI_INFO_NULL, &fh_in);
    if (rc != MPI_SUCCESS) {
        throw std::runtime_error("MPI_File_open failed on input: " + input_psraw);
    }

    // Rank 0 reads 16-byte header and broadcasts dimensions
    if (rank == 0) {
        MPI_File_read_at(fh_in, 0, &hdr, sizeof(PSRawHeader), MPI_BYTE, MPI_STATUS_IGNORE);
    }
    MPI_Bcast(&hdr, sizeof(PSRawHeader), MPI_BYTE, 0, MPI_COMM_WORLD);

    const int width = hdr.width;
    const int height = hdr.height;
    const int channels = hdr.channels;
    const int halo = 1;
    const int row_bytes = width * channels;

    report.width = width;
    report.height = height;
    report.channels = channels;

    auto parts = RowPartitioner::compute(height, width, channels, world_size);
    const int local_rows = parts[rank].num_rows;

    // Allocate strictly local padded buffer (zero full-image copy!)
    std::vector<uint8_t> local_padded(static_cast<size_t>(local_rows + 2 * halo) * row_bytes, 0);
    std::vector<uint8_t> local_output(static_cast<size_t>(local_rows) * row_bytes, 0);

    // 2. Collective Parallel Read at exact rank byte offset
    MPI_Offset read_offset = static_cast<MPI_Offset>(sizeof(PSRawHeader)) +
                             static_cast<MPI_Offset>(parts[rank].byte_offset);
    uint8_t* recv_ptr = local_padded.data() + static_cast<size_t>(halo) * row_bytes;
    MPI_File_read_at_all(fh_in, read_offset, recv_ptr, parts[rank].byte_count,
                         MPI_UNSIGNED_CHAR, MPI_STATUS_IGNORE);
    MPI_File_close(&fh_in);
    double t_after_read = MPI_Wtime();

    // 3. Non-blocking Halo Exchange across ranks
    int top_nbr = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    int bot_nbr = (rank < world_size - 1) ? rank + 1 : MPI_PROC_NULL;
    int halo_bytes = halo * row_bytes;

    MPI_Request reqs[4];
    MPI_Irecv(local_padded.data(), halo_bytes, MPI_UNSIGNED_CHAR, top_nbr, 20, MPI_COMM_WORLD, &reqs[0]);
    MPI_Irecv(local_padded.data() + static_cast<size_t>(halo + local_rows) * row_bytes, halo_bytes, MPI_UNSIGNED_CHAR, bot_nbr, 10, MPI_COMM_WORLD, &reqs[1]);
    MPI_Isend(local_padded.data() + static_cast<size_t>(halo) * row_bytes, halo_bytes, MPI_UNSIGNED_CHAR, top_nbr, 10, MPI_COMM_WORLD, &reqs[2]);
    MPI_Isend(local_padded.data() + static_cast<size_t>(local_rows) * row_bytes, halo_bytes, MPI_UNSIGNED_CHAR, bot_nbr, 20, MPI_COMM_WORLD, &reqs[3]);
    MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);

    if (rank == 0) {
        for (int h = 0; h < halo; ++h) {
            int sy = BorderPolicy::get_coordinate(h - halo, local_rows, border);
            uint8_t* dst = local_padded.data() + static_cast<size_t>(h) * row_bytes;
            if (sy >= 0) std::memcpy(dst, local_padded.data() + static_cast<size_t>(halo + sy) * row_bytes, row_bytes);
            else std::memset(dst, 0, row_bytes);
        }
    }
    if (rank == world_size - 1) {
        for (int h = 0; h < halo; ++h) {
            int sy = BorderPolicy::get_coordinate(local_rows + h, local_rows, border);
            uint8_t* dst = local_padded.data() + static_cast<size_t>(halo + local_rows + h) * row_bytes;
            if (sy >= 0) std::memcpy(dst, local_padded.data() + static_cast<size_t>(halo + sy) * row_bytes, row_bytes);
            else std::memset(dst, 0, row_bytes);
        }
    }
    double t_after_halo = MPI_Wtime();

    // 4. OpenMP Local Compute
    Kernel2D kx = KernelFactory::create_sobel_x();
    Kernel2D ky = KernelFactory::create_sobel_y();

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < local_rows; ++y) {
        const int py = y + halo;
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < channels; ++c) {
                float gx = 0.0f, gy = 0.0f;
                for (int ky_i = -1; ky_i <= 1; ++ky_i) {
                    for (int kx_i = -1; kx_i <= 1; ++kx_i) {
                        int sx = BorderPolicy::get_coordinate(x + kx_i, width, border);
                        if (sx >= 0) {
                            float val = static_cast<float>(local_padded[(static_cast<size_t>(py + ky_i) * width + sx) * channels + c]);
                            gx += val * kx.at(kx_i, ky_i);
                            gy += val * ky.at(kx_i, ky_i);
                        }
                    }
                }
                local_output[(static_cast<size_t>(y) * width + x) * channels + c] =
                    clamp_u8(std::sqrt(gx * gx + gy * gy));
            }
        }
    }
    double t_after_compute = MPI_Wtime();

    // 5. Collective Parallel File Open & Write (Output)
    MPI_File fh_out = MPI_FILE_NULL;
    rc = MPI_File_open(MPI_COMM_WORLD, const_cast<char*>(output_psraw.c_str()),
                       MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh_out);
    if (rc != MPI_SUCCESS) {
        throw std::runtime_error("MPI_File_open failed on output: " + output_psraw);
    }

    if (rank == 0) {
        MPI_File_write_at(fh_out, 0, &hdr, sizeof(PSRawHeader), MPI_BYTE, MPI_STATUS_IGNORE);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    MPI_Offset write_offset = static_cast<MPI_Offset>(sizeof(PSRawHeader)) +
                              static_cast<MPI_Offset>(parts[rank].byte_offset);
    MPI_File_write_at_all(fh_out, write_offset, local_output.data(), parts[rank].byte_count,
                          MPI_UNSIGNED_CHAR, MPI_STATUS_IGNORE);
    MPI_File_close(&fh_out);
    double t_end = MPI_Wtime();

    // Track Peak RAM across ranks
    double local_peak = MemoryMonitor::get_process_memory().peak_rss_mb;
    double max_peak = 0.0;
    MPI_Reduce(&local_peak, &max_peak, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    report.read_ms    = (t_after_read - t_start) * 1000.0;
    report.halo_ms    = (t_after_halo - t_after_read) * 1000.0;
    report.compute_ms = (t_after_compute - t_after_halo) * 1000.0;
    report.write_ms   = (t_end - t_after_compute) * 1000.0;
    report.total_ms   = (t_end - t_start) * 1000.0;
    report.peak_rank_ram_mb = max_peak;

    return report;
}

} // namespace pixelscale
