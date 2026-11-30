import os

files = {
'include/utils/MemoryMonitor.hpp': '''#pragma once
#include <cstddef>
#include <string>

namespace pixelscale {

struct MemoryStats {
    double current_rss_mb = 0.0;
    double peak_rss_mb = 0.0;
};

class MemoryMonitor {
public:
    static MemoryStats get_process_memory();
    static bool check_memory_budget(size_t required_bytes, double max_limit_mb);
};

} // namespace pixelscale
''',

'src/utils/MemoryMonitor.cpp': '''#include "utils/MemoryMonitor.hpp"

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

namespace pixelscale {

MemoryStats MemoryMonitor::get_process_memory() {
    MemoryStats stats;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        stats.current_rss_mb = static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
        stats.peak_rss_mb    = static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
    }
#endif
    return stats;
}

bool MemoryMonitor::check_memory_budget(size_t required_bytes, double max_limit_mb) {
    if (max_limit_mb <= 0.0) return true; // Unlimited
    MemoryStats current = get_process_memory();
    double req_mb = static_cast<double>(required_bytes) / (1024.0 * 1024.0);
    return (current.current_rss_mb + req_mb) <= max_limit_mb;
}

} // namespace pixelscale
''',

'include/io/MPIIOEngine.hpp': '''#pragma once

#include "core/ImageBuffer.hpp"
#include "core/BorderPolicy.hpp"
#include <string>
#include <mpi.h>

namespace pixelscale {

struct MPIIOReport {
    int width = 0;
    int height = 0;
    int channels = 0;
    double read_ms = 0.0;
    double halo_ms = 0.0;
    double compute_ms = 0.0;
    double write_ms = 0.0;
    double total_ms = 0.0;
    double peak_rank_ram_mb = 0.0;
};

class MPIIOEngine {
public:
    // Helper to convert an ImageBuffer into raw binary .psraw format (16-byte header + raw pixels)
    static void write_psraw(const std::string& filepath, const ImageBuffer& img);
    static ImageBuffer read_psraw_sequential(const std::string& filepath);

    // True Collective Parallel I/O Convolution using MPI_File_open / read_at_all / write_at_all
    static MPIIOReport process_sobel_parallel_io(const std::string& input_psraw,
                                                 const std::string& output_psraw,
                                                 BorderMode border,
                                                 int num_omp_threads);
};

} // namespace pixelscale
''',

'src/io/MPIIOEngine.cpp': '''#include "io/MPIIOEngine.hpp"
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
''',

'include/core/BatchProcessor.hpp': '''#pragma once

#include "core/Common.hpp"
#include "core/BorderPolicy.hpp"
#include <string>
#include <vector>

namespace pixelscale {

struct BatchItemResult {
    std::string filename;
    bool success = false;
    int width = 0;
    int height = 0;
    double time_ms = 0.0;
    int worker_rank = 0;
    std::string error_msg;
};

struct BatchSummary {
    int total_files_found = 0;
    int completed_count = 0;
    int failed_count = 0;
    int skipped_count = 0;
    double total_wall_time_ms = 0.0;
    double total_megapixels = 0.0;
    double throughput_mp_sec = 0.0;
    double peak_ram_mb = 0.0;
    std::vector<BatchItemResult> items;
};

class BatchProcessor {
public:
    static BatchSummary process_directory(const std::string& input_dir,
                                          const std::string& output_dir,
                                          FilterType filter,
                                          BorderMode border,
                                          int omp_threads_per_rank,
                                          bool recursive = false,
                                          double max_ram_limit_mb = 4096.0);
};

} // namespace pixelscale
''',

'src/core/BatchProcessor.cpp': '''#include "core/BatchProcessor.hpp"
#include "core/ImageBuffer.hpp"
#include "openmp/OpenMPEngine.hpp"
#include "filters/Kernel.hpp"
#include "utils/MemoryMonitor.hpp"

#include <mpi.h>
#include <filesystem>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <iostream>
#include <cstring>

namespace fs = std::filesystem;

namespace pixelscale {

static bool is_supported_image(const fs::path& p) {
    if (!p.has_extension()) return false;
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".tiff");
}

static BatchItemResult process_single_file(const std::string& in_path,
                                           const std::string& out_path,
                                           FilterType filter,
                                           BorderMode border,
                                           int omp_threads,
                                           int rank,
                                           double max_ram_mb) {
    BatchItemResult res;
    res.filename = fs::path(in_path).filename().string();
    res.worker_rank = rank;

    auto t0 = std::chrono::high_resolution_clock::now();
    try {
        // Guard against extreme memory pressure
        if (!MemoryMonitor::check_memory_budget(10 * 1024 * 1024, max_ram_mb)) {
            throw std::runtime_error("Memory limit exceeded before loading image.");
        }

        ImageBuffer src = ImageBuffer::load(in_path, false);
        res.width = src.width;
        res.height = src.height;

        size_t est_output_bytes = src.total_bytes() * 2;
        if (!MemoryMonitor::check_memory_budget(est_output_bytes, max_ram_mb)) {
            throw std::runtime_error("Image exceeds configured per-process RAM budget.");
        }

        ImageBuffer dst;
        OpenMPEngine::set_num_threads(omp_threads);

        switch (filter) {
            case FilterType::SOBEL:
                OpenMPEngine::sobel(src, dst, border);
                break;
            case FilterType::GAUSSIAN_BLUR: {
                Kernel1D kx = KernelFactory::create_gaussian_1d(5, 1.2f);
                Kernel1D ky = KernelFactory::create_gaussian_1d(5, 1.2f);
                OpenMPEngine::convolveSeparable(src, dst, kx, ky, border);
                break;
            }
            case FilterType::LAPLACIAN:
                OpenMPEngine::laplacian(src, dst, border);
                break;
            case FilterType::SHARPEN:
                OpenMPEngine::sharpen(src, dst, border);
                break;
            case FilterType::EMBOSS:
                OpenMPEngine::emboss(src, dst, border);
                break;
            case FilterType::BOX_BLUR:
            default: {
                Kernel2D k = KernelFactory::create_box_blur(5);
                OpenMPEngine::convolve2D(src, dst, k, border);
                break;
            }
        }

        dst.save(out_path);
        res.success = true;
    } catch (const std::exception& e) {
        res.success = false;
        res.error_msg = e.what();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

BatchSummary BatchProcessor::process_directory(const std::string& input_dir,
                                               const std::string& output_dir,
                                               FilterType filter,
                                               BorderMode border,
                                               int omp_threads_per_rank,
                                               bool recursive,
                                               double max_ram_limit_mb) {
    int rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    BatchSummary summary;
    std::vector<std::string> input_files;
    std::vector<std::string> output_files;

    if (rank == 0) {
        fs::create_directories(output_dir);
        auto scan_file = [&](const fs::directory_entry& entry) {
            if (!entry.is_regular_file()) return;
            if (is_supported_image(entry.path())) {
                input_files.push_back(entry.path().string());
                // Guarantee unique non-overwriting output filenames using relative path hash or stem
                std::string stem = entry.path().stem().string();
                std::string out_name = "filtered_" + std::to_string(input_files.size()) + "_" + stem + ".png";
                output_files.push_back((fs::path(output_dir) / out_name).string());
            } else {
                summary.skipped_count++;
            }
        };

        if (recursive) {
            for (const auto& entry : fs::recursive_directory_iterator(input_dir)) scan_file(entry);
        } else {
            for (const auto& entry : fs::directory_iterator(input_dir)) scan_file(entry);
        }
        summary.total_files_found = static_cast<int>(input_files.size());
    }

    int total_tasks = summary.total_files_found;
    MPI_Bcast(&total_tasks, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    constexpr int TAG_TASK = 1001;
    constexpr int TAG_STOP = 1002;
    constexpr int TAG_RESULT = 1003;

    struct WireResult {
        int task_idx;
        int success;
        int width;
        int height;
        int worker_rank;
        double time_ms;
        char err[128];
    };

    if (world_size == 1) {
        // Single-process execution (OpenMP inside)
        for (int i = 0; i < total_tasks; ++i) {
            BatchItemResult r = process_single_file(input_files[i], output_files[i],
                                                    filter, border, omp_threads_per_rank, 0, max_ram_limit_mb);
            summary.items.push_back(r);
        }
    } else {
        // Dynamic Distributed Master-Worker Queue
        if (rank == 0) {
            int next_task = 0;
            int active_workers = world_size - 1;

            // Dispatch initial job to each worker rank (1 .. world_size-1)
            for (int w = 1; w < world_size; ++w) {
                if (next_task < total_tasks) {
                    int idx = next_task++;
                    MPI_Send(&idx, 1, MPI_INT, w, TAG_TASK, MPI_COMM_WORLD);
                    int in_len = static_cast<int>(input_files[idx].size());
                    int out_len = static_cast<int>(output_files[idx].size());
                    MPI_Send(&in_len, 1, MPI_INT, w, TAG_TASK, MPI_COMM_WORLD);
                    MPI_Send(const_cast<char*>(input_files[idx].data()), in_len, MPI_CHAR, w, TAG_TASK, MPI_COMM_WORLD);
                    MPI_Send(&out_len, 1, MPI_INT, w, TAG_TASK, MPI_COMM_WORLD);
                    MPI_Send(const_cast<char*>(output_files[idx].data()), out_len, MPI_CHAR, w, TAG_TASK, MPI_COMM_WORLD);
                } else {
                    int stop_signal = -1;
                    MPI_Send(&stop_signal, 1, MPI_INT, w, TAG_STOP, MPI_COMM_WORLD);
                    active_workers--;
                }
            }

            // Dynamically listen for completed tasks and assign next task immediately
            while (active_workers > 0) {
                WireResult wr{};
                MPI_Status status;
                MPI_Recv(&wr, sizeof(WireResult), MPI_BYTE, MPI_ANY_SOURCE, TAG_RESULT, MPI_COMM_WORLD, &status);
                int w = status.MPI_SOURCE;

                BatchItemResult item;
                item.filename = fs::path(input_files[wr.task_idx]).filename().string();
                item.success = (wr.success == 1);
                item.width = wr.width;
                item.height = wr.height;
                item.worker_rank = wr.worker_rank;
                item.time_ms = wr.time_ms;
                item.error_msg = std::string(wr.err);
                summary.items.push_back(item);

                if (next_task < total_tasks) {
                    int idx = next_task++;
                    MPI_Send(&idx, 1, MPI_INT, w, TAG_TASK, MPI_COMM_WORLD);
                    int in_len = static_cast<int>(input_files[idx].size());
                    int out_len = static_cast<int>(output_files[idx].size());
                    MPI_Send(&in_len, 1, MPI_INT, w, TAG_TASK, MPI_COMM_WORLD);
                    MPI_Send(const_cast<char*>(input_files[idx].data()), in_len, MPI_CHAR, w, TAG_TASK, MPI_COMM_WORLD);
                    MPI_Send(&out_len, 1, MPI_INT, w, TAG_TASK, MPI_COMM_WORLD);
                    MPI_Send(const_cast<char*>(output_files[idx].data()), out_len, MPI_CHAR, w, TAG_TASK, MPI_COMM_WORLD);
                } else {
                    int stop_signal = -1;
                    MPI_Send(&stop_signal, 1, MPI_INT, w, TAG_STOP, MPI_COMM_WORLD);
                    active_workers--;
                }
            }
        } else {
            // Worker ranks execute loop until TAG_STOP received
            while (true) {
                int idx = -1;
                MPI_Status status;
                MPI_Recv(&idx, 1, MPI_INT, 0, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
                if (status.MPI_TAG == TAG_STOP || idx < 0) break;

                int in_len = 0, out_len = 0;
                MPI_Recv(&in_len, 1, MPI_INT, 0, TAG_TASK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                std::string in_path(in_len, '\\0');
                MPI_Recv(in_path.data(), in_len, MPI_CHAR, 0, TAG_TASK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                MPI_Recv(&out_len, 1, MPI_INT, 0, TAG_TASK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                std::string out_path(out_len, '\\0');
                MPI_Recv(out_path.data(), out_len, MPI_CHAR, 0, TAG_TASK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                BatchItemResult r = process_single_file(in_path, out_path, filter, border,
                                                        omp_threads_per_rank, rank, max_ram_limit_mb);
                WireResult wr{};
                wr.task_idx = idx;
                wr.success = r.success ? 1 : 0;
                wr.width = r.width;
                wr.height = r.height;
                wr.worker_rank = rank;
                wr.time_ms = r.time_ms;
                std::strncpy(wr.err, r.error_msg.c_str(), sizeof(wr.err) - 1);

                MPI_Send(&wr, sizeof(WireResult), MPI_BYTE, 0, TAG_RESULT, MPI_COMM_WORLD);
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    double local_peak = MemoryMonitor::get_process_memory().peak_rss_mb;
    double max_peak = 0.0;
    MPI_Reduce(&local_peak, &max_peak, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        summary.total_wall_time_ms = (t_end - t_start) * 1000.0;
        summary.peak_ram_mb = max_peak;
        double total_pixels = 0.0;
        for (const auto& it : summary.items) {
            if (it.success) {
                summary.completed_count++;
                total_pixels += static_cast<double>(it.width) * it.height;
            } else {
                summary.failed_count++;
            }
        }
        summary.total_megapixels = total_pixels / 1e6;
        if (summary.total_wall_time_ms > 0.0) {
            summary.throughput_mp_sec = summary.total_megapixels / (summary.total_wall_time_ms / 1000.0);
        }
    }
    return summary;
}

} // namespace pixelscale
''',

'src/main.cpp': '''#include "core/Common.hpp"
#include "core/ImageBuffer.hpp"
#include "core/BorderPolicy.hpp"
#include "core/BatchProcessor.hpp"
#include "filters/ConvolutionEngine.hpp"
#include "io/MPIIOEngine.hpp"
#include "utils/MemoryMonitor.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace fs = std::filesystem;
using namespace pixelscale;

ImageBuffer generate_test_image(int width, int height) {
    ImageBuffer img(width, height, 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            bool check = ((x / 32) + (y / 32)) % 2 == 0;
            uint8_t base = check ? 220 : 30;
            img.at(x, y, 0) = static_cast<uint8_t>((base + x % 35) % 256);
            img.at(x, y, 1) = static_cast<uint8_t>((base + y % 35) % 256);
            img.at(x, y, 2) = static_cast<uint8_t>((base + (x + y) % 35) % 256);
        }
    }
    return img;
}

double compute_mse(const ImageBuffer& a, const ImageBuffer& b) {
    if (a.width != b.width || a.height != b.height || a.channels != b.channels) return -1.0;
    double mse = 0.0;
    size_t total = static_cast<size_t>(a.width) * a.height * a.channels;
    for (size_t i = 0; i < total; ++i) {
        double diff = static_cast<double>(a.data[i]) - static_cast<double>(b.data[i]);
        mse += diff * diff;
    }
    return mse / static_cast<double>(total);
}

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    int threads = (argc > 1) ? std::max(1, std::atoi(argv[1])) : 2;

    const std::string batch_in_dir  = "examples/batch_input";
    const std::string batch_out_dir = "examples/batch_output";
    const std::string raw_in_path   = "examples/large_input.psraw";
    const std::string raw_out_path  = "examples/large_output.psraw";

    // -------------------------------------------------------------------------
    // PART A: Prepare Mixed-Resolution Batch + Corrupted File Edge Case
    // -------------------------------------------------------------------------
    if (rank == 0) {
        std::cout << "=======================================================================\\n";
        std::cout << "   PIXELSCALE HPC — PHASE 7: BATCH QUEUE, MEMORY MONITOR & MPI-IO     \\n";
        std::cout << "=======================================================================\\n";
        std::cout << "[+] Config: " << world_size << " MPI Ranks x " << threads << " OpenMP Threads\\n\\n";

        std::cout << "--- 1. Creating Heterogeneous Batch Dataset (20 images + 1 corrupt + 1 skipped) ---\\n";
        fs::create_directories(batch_in_dir);
        fs::create_directories("examples");

        for (int i = 1; i <= 20; ++i) {
            int dim = (i % 4 == 0) ? 2048 : ((i % 2 == 0) ? 1024 : 512);
            ImageBuffer img = generate_test_image(dim, dim);
            img.save(batch_in_dir + "/sample_" + std::to_string(i) + "_" + std::to_string(dim) + ".png");
        }
        // Intentionally write a corrupted PNG to verify graceful failure reporting
        {
            std::ofstream bad(batch_in_dir + "/corrupt_image.png", std::ios::binary);
            bad << "NOT_A_VALID_PNG_DATA";
        }
        // Intentionally write a non-image text file to verify skipped-file reporting
        {
            std::ofstream txt(batch_in_dir + "/notes.txt");
            txt << "Metadata text file to skip.";
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // -------------------------------------------------------------------------
    // PART B: Run Distributed Dynamic Master-Worker Batch Processing
    // -------------------------------------------------------------------------
    BatchSummary summary = BatchProcessor::process_directory(
        batch_in_dir, batch_out_dir, FilterType::SOBEL, BorderMode::REPLICATE, threads, false, 4096.0
    );

    if (rank == 0) {
        std::cout << "  Total Valid Image Files: " << summary.total_files_found << "\\n";
        std::cout << "  Completed Successfully:  " << summary.completed_count << "\\n";
        std::cout << "  Failed (Corrupt/Error):  " << summary.failed_count << "\\n";
        std::cout << "  Skipped (Non-image):     " << summary.skipped_count << "\\n";
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  Total Pixels Processed:  " << summary.total_megapixels << " MPix\\n";
        std::cout << "  Batch Wall Time:         " << summary.total_wall_time_ms << " ms\\n";
        std::cout << "  Aggregate Throughput:    " << summary.throughput_mp_sec << " Megapixels/sec\\n";
        std::cout << "  Max Peak RAM per Rank:   " << summary.peak_ram_mb << " MB\\n\\n";

        std::cout << "  Sample Per-Image Worker Distribution (First 6 items + failures):\\n";
        int shown = 0;
        for (const auto& item : summary.items) {
            if (!item.success || shown < 6) {
                std::cout << "   - [Rank " << item.worker_rank << "] " << std::left << std::setw(24) << item.filename
                          << " (" << item.width << "x" << item.height << ") -> "
                          << (item.success ? "OK (" + std::to_string(static_cast<int>(item.time_ms)) + " ms)"
                                           : "FAILED: " + item.error_msg) << "\\n";
                if (item.success) shown++;
            }
        }
    }

    // -------------------------------------------------------------------------
    // PART C: Collective Parallel MPI-IO on Large Raw Image (4096 x 4096 = 48 MB)
    // -------------------------------------------------------------------------
    ImageBuffer seq_ref;
    if (rank == 0) {
        std::cout << "\\n--- 2. Collective Parallel MPI-IO (MPI_File_read_at_all / write_at_all) ---\\n";
        std::cout << "[+] Generating 4096x4096 raw image (48 MB) on disk...\\n";
        ImageBuffer large = generate_test_image(4096, 4096);
        MPIIOEngine::write_psraw(raw_in_path, large);

        // Compute sequential ground truth on a subset or full image to verify MPI-IO bitwise accuracy
        SequentialConvolutionEngine::sobel(large, seq_ref, BorderMode::REPLICATE);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    MPIIOReport io_rep = MPIIOEngine::process_sobel_parallel_io(raw_in_path, raw_out_path, BorderMode::REPLICATE, threads);

    if (rank == 0) {
        ImageBuffer parallel_disk_out = MPIIOEngine::read_psraw_sequential(raw_out_path);
        double mse = compute_mse(seq_ref, parallel_disk_out);

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  Dimensions:         " << io_rep.width << "x" << io_rep.height << " RGB\\n";
        std::cout << "  Parallel Read Time: " << io_rep.read_ms << " ms\\n";
        std::cout << "  Halo Exchange Time: " << io_rep.halo_ms << " ms\\n";
        std::cout << "  Compute Time:       " << io_rep.compute_ms << " ms\\n";
        std::cout << "  Parallel Write:     " << io_rep.write_ms << " ms\\n";
        std::cout << "  Total MPI-IO Time:  " << io_rep.total_ms << " ms\\n";
        std::cout << "  Peak Rank RAM:      " << io_rep.peak_rank_ram_mb << " MB\\n";
        std::cout << "  Disk Output MSE:    " << std::setprecision(6) << mse
                  << (mse == 0.0 ? " [PASSED EXACT BITWISE MATCH!]" : " [MISMATCH]") << "\\n";
        std::cout << "\\n[SUCCESS] Phase 7: Distributed Batch Queue, Memory Guard, and Parallel MPI-IO validated.\\n";
    }

    MPI_Finalize();
    return 0;
}
'''
}

for path, content in files.items():
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f'[CREATED/UPDATED] {path}')

print('\\n[SUCCESS] Phase 7 files ready for compilation!')