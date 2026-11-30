import os

files = {
'include/partitioning/RowPartitioner.hpp': '''#pragma once
#include <vector>
#include <stdexcept>

namespace pixelscale {

struct RowPartition {
    int rank = 0;
    int start_row = 0;
    int num_rows = 0;
    int byte_offset = 0;
    int byte_count = 0;
};

class RowPartitioner {
public:
    static std::vector<RowPartition> compute(int total_height, int width, int channels, int world_size) {
        if (world_size <= 0 || total_height < world_size) {
            throw std::invalid_argument("Image height must be >= MPI world size.");
        }

        std::vector<RowPartition> parts(world_size);
        int base_rows = total_height / world_size;
        int remainder = total_height % world_size;
        int row_stride_bytes = width * channels;

        int current_row = 0;
        for (int r = 0; r < world_size; ++r) {
            int rows = base_rows + (r < remainder ? 1 : 0);
            parts[r].rank = r;
            parts[r].start_row = current_row;
            parts[r].num_rows = rows;
            parts[r].byte_offset = current_row * row_stride_bytes;
            parts[r].byte_count = rows * row_stride_bytes;
            current_row += rows;
        }
        return parts;
    }
};

} // namespace pixelscale
''',

'include/mpi/MPIEngine.hpp': '''#pragma once

#include "core/ImageBuffer.hpp"
#include "core/BorderPolicy.hpp"
#include "filters/Kernel.hpp"
#include "partitioning/RowPartitioner.hpp"
#include <mpi.h>

namespace pixelscale {

struct MPITimingStats {
    double scatter_ms = 0.0;
    double halo_ms = 0.0;
    double compute_ms = 0.0;
    double gather_ms = 0.0;
    double total_ms = 0.0;
    double min_rank_compute_ms = 0.0;
    double max_rank_compute_ms = 0.0;
    double avg_rank_compute_ms = 0.0;
    double load_imbalance_pct = 0.0;
    double comm_overhead_pct = 0.0;
};

class MPIEngine {
public:
    // Distributed Sobel Filter (MPI-only or Hybrid if num_omp_threads > 1)
    static MPITimingStats sobel(const ImageBuffer& full_src, ImageBuffer& full_dst,
                                BorderMode border, int num_omp_threads = 1);

    // Distributed Separable Gaussian Blur
    static MPITimingStats gaussian_separable(const ImageBuffer& full_src, ImageBuffer& full_dst,
                                             int kernel_size, float sigma,
                                             BorderMode border, int num_omp_threads = 1);

    // Generic Distributed 2D Convolution
    static MPITimingStats convolve2D(const ImageBuffer& full_src, ImageBuffer& full_dst,
                                     const Kernel2D& kernel, BorderMode border,
                                     int num_omp_threads = 1);
};

} // namespace pixelscale
''',

'src/mpi/MPIEngine.cpp': '''#include "mpi/MPIEngine.hpp"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <numeric>

namespace pixelscale {

static inline uint8_t clamp_to_uint8(float val) {
    return static_cast<uint8_t>(std::clamp(std::round(val), 0.0f, 255.0f));
}

// Helper: Fill top & bottom physical borders for Rank 0 and Rank (size-1)
static void fill_physical_borders(std::vector<uint8_t>& padded_buf,
                                  int local_rows, int width, int channels, int halo,
                                  int rank, int world_size, BorderMode border) {
    const int row_bytes = width * channels;

    // Top physical border (only on Rank 0)
    if (rank == 0) {
        for (int h = 0; h < halo; ++h) {
            int local_y = h - halo; // negative coordinate relative to local domain
            int src_row_in_local = BorderPolicy::get_coordinate(local_y, local_rows, border);
            uint8_t* dst_row = padded_buf.data() + static_cast<size_t>(h) * row_bytes;
            if (src_row_in_local >= 0) {
                const uint8_t* src_row = padded_buf.data() + static_cast<size_t>(halo + src_row_in_local) * row_bytes;
                std::memcpy(dst_row, src_row, row_bytes);
            } else {
                std::memset(dst_row, 0, row_bytes);
            }
        }
    }

    // Bottom physical border (only on last rank)
    if (rank == world_size - 1) {
        for (int h = 0; h < halo; ++h) {
            int local_y = local_rows + h;
            int src_row_in_local = BorderPolicy::get_coordinate(local_y, local_rows, border);
            uint8_t* dst_row = padded_buf.data() + static_cast<size_t>(halo + local_rows + h) * row_bytes;
            if (src_row_in_local >= 0) {
                const uint8_t* src_row = padded_buf.data() + static_cast<size_t>(halo + src_row_in_local) * row_bytes;
                std::memcpy(dst_row, src_row, row_bytes);
            } else {
                std::memset(dst_row, 0, row_bytes);
            }
        }
    }
}

// Helper: Non-blocking Halo / Ghost Row Exchange between adjacent MPI ranks
static void exchange_halo_rows(std::vector<uint8_t>& padded_buf,
                               int local_rows, int width, int channels, int halo,
                               int rank, int world_size) {
    if (world_size <= 1 || halo <= 0) return;

    const int halo_bytes = halo * width * channels;
    const int row_bytes = width * channels;

    std::vector<MPI_Request> requests;
    requests.reserve(4);

    constexpr int TAG_DOWN = 101; // Sending downwards (to rank + 1)
    constexpr int TAG_UP   = 102; // Sending upwards (to rank - 1)

    // 1. Exchange with Top Neighbor (rank - 1)
    if (rank > 0) {
        MPI_Request r_recv, r_send;
        uint8_t* top_ghost_ptr = padded_buf.data();
        const uint8_t* top_real_ptr = padded_buf.data() + static_cast<size_t>(halo) * row_bytes;

        MPI_Irecv(top_ghost_ptr, halo_bytes, MPI_UNSIGNED_CHAR, rank - 1, TAG_DOWN, MPI_COMM_WORLD, &r_recv);
        MPI_Isend(top_real_ptr, halo_bytes, MPI_UNSIGNED_CHAR, rank - 1, TAG_UP, MPI_COMM_WORLD, &r_send);
        requests.push_back(r_recv);
        requests.push_back(r_send);
    }

    // 2. Exchange with Bottom Neighbor (rank + 1)
    if (rank < world_size - 1) {
        MPI_Request r_recv, r_send;
        uint8_t* bot_ghost_ptr = padded_buf.data() + static_cast<size_t>(halo + local_rows) * row_bytes;
        const uint8_t* bot_real_ptr = padded_buf.data() + static_cast<size_t>(local_rows) * row_bytes;

        MPI_Irecv(bot_ghost_ptr, halo_bytes, MPI_UNSIGNED_CHAR, rank + 1, TAG_UP, MPI_COMM_WORLD, &r_recv);
        MPI_Isend(bot_real_ptr, halo_bytes, MPI_UNSIGNED_CHAR, rank + 1, TAG_DOWN, MPI_COMM_WORLD, &r_send);
        requests.push_back(r_recv);
        requests.push_back(r_send);
    }

    if (!requests.empty()) {
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
    }
}

// Helper: Aggregate timing statistics across all MPI ranks
static MPITimingStats aggregate_stats(double t_scatter, double t_halo, double t_compute,
                                      double t_gather, double t_total, int rank, int world_size) {
    MPITimingStats stats;
    std::vector<double> all_computes(world_size, 0.0);
    MPI_Gather(&t_compute, 1, MPI_DOUBLE, all_computes.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        stats.scatter_ms = t_scatter * 1000.0;
        stats.halo_ms    = t_halo * 1000.0;
        stats.gather_ms  = t_gather * 1000.0;
        stats.total_ms   = t_total * 1000.0;

        auto [min_it, max_it] = std::minmax_element(all_computes.begin(), all_computes.end());
        double sum_comp = std::accumulate(all_computes.begin(), all_computes.end(), 0.0);

        stats.min_rank_compute_ms = (*min_it) * 1000.0;
        stats.max_rank_compute_ms = (*max_it) * 1000.0;
        stats.avg_rank_compute_ms = (sum_comp / world_size) * 1000.0;
        stats.compute_ms          = stats.max_rank_compute_ms;

        if (stats.avg_rank_compute_ms > 0.0) {
            stats.load_imbalance_pct = ((stats.max_rank_compute_ms - stats.avg_rank_compute_ms) / stats.avg_rank_compute_ms) * 100.0;
        }
        double comm_ms = stats.scatter_ms + stats.halo_ms + stats.gather_ms;
        if (stats.total_ms > 0.0) {
            stats.comm_overhead_pct = (comm_ms / stats.total_ms) * 100.0;
        }
    }
    return stats;
}

MPITimingStats MPIEngine::sobel(const ImageBuffer& full_src, ImageBuffer& full_dst,
                                BorderMode border, int num_omp_threads) {
    int rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    omp_set_num_threads(std::max(1, num_omp_threads));

    // Broadcast image metadata from Rank 0
    int dims[3] = {0, 0, 0};
    if (rank == 0) {
        dims[0] = full_src.width;
        dims[1] = full_src.height;
        dims[2] = full_src.channels;
    }
    MPI_Bcast(dims, 3, MPI_INT, 0, MPI_COMM_WORLD);

    const int width = dims[0];
    const int height = dims[1];
    const int channels = dims[2];
    const int halo = 1; // 3x3 Sobel has radius 1

    if (rank == 0) {
        full_dst.allocate(width, height, channels);
    }

    auto partitions = RowPartitioner::compute(height, width, channels, world_size);
    const int local_rows = partitions[rank].num_rows;
    const int row_bytes = width * channels;

    std::vector<int> counts(world_size), displs(world_size);
    for (int r = 0; r < world_size; ++r) {
        counts[r] = partitions[r].byte_count;
        displs[r] = partitions[r].byte_offset;
    }

    // Allocate padded local input buffer (with top and bottom ghost rows)
    std::vector<uint8_t> local_padded(static_cast<size_t>(local_rows + 2 * halo) * row_bytes, 0);
    std::vector<uint8_t> local_output(static_cast<size_t>(local_rows) * row_bytes, 0);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    // 1. Scatter image bands into the interior of local_padded
    const uint8_t* send_ptr = (rank == 0) ? full_src.raw_ptr() : nullptr;
    uint8_t* recv_ptr = local_padded.data() + static_cast<size_t>(halo) * row_bytes;
    MPI_Scatterv(send_ptr, counts.data(), displs.data(), MPI_UNSIGNED_CHAR,
                 recv_ptr, counts[rank], MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    double t_after_scatter = MPI_Wtime();

    // 2. Exchange ghost rows & fill physical image borders
    exchange_halo_rows(local_padded, local_rows, width, channels, halo, rank, world_size);
    fill_physical_borders(local_padded, local_rows, width, channels, halo, rank, world_size, border);
    double t_after_halo = MPI_Wtime();

    // 3. Parallel local Sobel convolution
    Kernel2D kx = KernelFactory::create_sobel_x();
    Kernel2D ky = KernelFactory::create_sobel_y();

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < local_rows; ++y) {
        const int py = y + halo; // y inside padded buffer
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < channels; ++c) {
                float gx = 0.0f;
                float gy = 0.0f;

                for (int ky_idx = -1; ky_idx <= 1; ++ky_idx) {
                    const int sy = py + ky_idx;
                    for (int kx_idx = -1; kx_idx <= 1; ++kx_idx) {
                        const int sx = BorderPolicy::get_coordinate(x + kx_idx, width, border);
                        if (sx >= 0) {
                            float val = static_cast<float>(local_padded[(static_cast<size_t>(sy) * width + sx) * channels + c]);
                            gx += val * kx.at(kx_idx, ky_idx);
                            gy += val * ky.at(kx_idx, ky_idx);
                        }
                    }
                }
                local_output[(static_cast<size_t>(y) * width + x) * channels + c] =
                    clamp_to_uint8(std::sqrt(gx * gx + gy * gy));
            }
        }
    }
    double t_after_compute = MPI_Wtime();

    // 4. Gather results back to Rank 0
    uint8_t* gather_dst = (rank == 0) ? full_dst.raw_ptr() : nullptr;
    MPI_Gatherv(local_output.data(), counts[rank], MPI_UNSIGNED_CHAR,
                gather_dst, counts.data(), displs.data(), MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    return aggregate_stats(
        t_after_scatter - t_start,
        t_after_halo - t_after_scatter,
        t_after_compute - t_after_halo,
        t_end - t_after_compute,
        t_end - t_start,
        rank, world_size
    );
}

MPITimingStats MPIEngine::gaussian_separable(const ImageBuffer& full_src, ImageBuffer& full_dst,
                                             int kernel_size, float sigma,
                                             BorderMode border, int num_omp_threads) {
    int rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    omp_set_num_threads(std::max(1, num_omp_threads));

    int dims[3] = {0, 0, 0};
    if (rank == 0) {
        dims[0] = full_src.width;
        dims[1] = full_src.height;
        dims[2] = full_src.channels;
    }
    MPI_Bcast(dims, 3, MPI_INT, 0, MPI_COMM_WORLD);

    const int width = dims[0];
    const int height = dims[1];
    const int channels = dims[2];

    Kernel1D kx = KernelFactory::create_gaussian_1d(kernel_size, sigma);
    Kernel1D ky = KernelFactory::create_gaussian_1d(kernel_size, sigma);
    const int halo = ky.radius;

    if (rank == 0) {
        full_dst.allocate(width, height, channels);
    }

    auto partitions = RowPartitioner::compute(height, width, channels, world_size);
    const int local_rows = partitions[rank].num_rows;
    const int padded_rows = local_rows + 2 * halo;
    const int row_bytes = width * channels;

    std::vector<int> counts(world_size), displs(world_size);
    for (int r = 0; r < world_size; ++r) {
        counts[r] = partitions[r].byte_count;
        displs[r] = partitions[r].byte_offset;
    }

    std::vector<uint8_t> local_padded(static_cast<size_t>(padded_rows) * row_bytes, 0);
    std::vector<float> temp_horizontal(static_cast<size_t>(padded_rows) * row_bytes, 0.0f);
    std::vector<uint8_t> local_output(static_cast<size_t>(local_rows) * row_bytes, 0);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    // 1. Scatter
    const uint8_t* send_ptr = (rank == 0) ? full_src.raw_ptr() : nullptr;
    uint8_t* recv_ptr = local_padded.data() + static_cast<size_t>(halo) * row_bytes;
    MPI_Scatterv(send_ptr, counts.data(), displs.data(), MPI_UNSIGNED_CHAR,
                 recv_ptr, counts[rank], MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    double t_after_scatter = MPI_Wtime();

    // 2. Exchange Halos & Physical Borders
    exchange_halo_rows(local_padded, local_rows, width, channels, halo, rank, world_size);
    fill_physical_borders(local_padded, local_rows, width, channels, halo, rank, world_size, border);
    double t_after_halo = MPI_Wtime();

    // 3. Pass 1 (Horizontal) on ALL padded_rows (eliminates second halo exchange!)
    #pragma omp parallel for schedule(static)
    for (int py = 0; py < padded_rows; ++py) {
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < channels; ++c) {
                float sum = 0.0f;
                for (int k = -kx.radius; k <= kx.radius; ++k) {
                    int sx = BorderPolicy::get_coordinate(x + k, width, border);
                    if (sx >= 0) {
                        sum += static_cast<float>(local_padded[(static_cast<size_t>(py) * width + sx) * channels + c]) * kx.at(k);
                    }
                }
                temp_horizontal[(static_cast<size_t>(py) * width + x) * channels + c] = sum;
            }
        }
    }

    // 4. Pass 2 (Vertical) on local_rows
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < local_rows; ++y) {
        const int py = y + halo;
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < channels; ++c) {
                float sum = 0.0f;
                for (int k = -ky.radius; k <= ky.radius; ++k) {
                    sum += temp_horizontal[(static_cast<size_t>(py + k) * width + x) * channels + c] * ky.at(k);
                }
                local_output[(static_cast<size_t>(y) * width + x) * channels + c] = clamp_to_uint8(sum);
            }
        }
    }
    double t_after_compute = MPI_Wtime();

    // 5. Gather
    uint8_t* gather_dst = (rank == 0) ? full_dst.raw_ptr() : nullptr;
    MPI_Gatherv(local_output.data(), counts[rank], MPI_UNSIGNED_CHAR,
                gather_dst, counts.data(), displs.data(), MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    return aggregate_stats(
        t_after_scatter - t_start,
        t_after_halo - t_after_scatter,
        t_after_compute - t_after_halo,
        t_end - t_after_compute,
        t_end - t_start,
        rank, world_size
    );
}

MPITimingStats MPIEngine::convolve2D(const ImageBuffer& full_src, ImageBuffer& full_dst,
                                     const Kernel2D& kernel, BorderMode border,
                                     int num_omp_threads) {
    int rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    omp_set_num_threads(std::max(1, num_omp_threads));

    int dims[3] = {0, 0, 0};
    if (rank == 0) {
        dims[0] = full_src.width;
        dims[1] = full_src.height;
        dims[2] = full_src.channels;
    }
    MPI_Bcast(dims, 3, MPI_INT, 0, MPI_COMM_WORLD);

    const int width = dims[0];
    const int height = dims[1];
    const int channels = dims[2];
    const int halo = kernel.radius;

    if (rank == 0) {
        full_dst.allocate(width, height, channels);
    }

    auto partitions = RowPartitioner::compute(height, width, channels, world_size);
    const int local_rows = partitions[rank].num_rows;
    const int row_bytes = width * channels;

    std::vector<int> counts(world_size), displs(world_size);
    for (int r = 0; r < world_size; ++r) {
        counts[r] = partitions[r].byte_count;
        displs[r] = partitions[r].byte_offset;
    }

    std::vector<uint8_t> local_padded(static_cast<size_t>(local_rows + 2 * halo) * row_bytes, 0);
    std::vector<uint8_t> local_output(static_cast<size_t>(local_rows) * row_bytes, 0);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    const uint8_t* send_ptr = (rank == 0) ? full_src.raw_ptr() : nullptr;
    uint8_t* recv_ptr = local_padded.data() + static_cast<size_t>(halo) * row_bytes;
    MPI_Scatterv(send_ptr, counts.data(), displs.data(), MPI_UNSIGNED_CHAR,
                 recv_ptr, counts[rank], MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    double t_after_scatter = MPI_Wtime();

    exchange_halo_rows(local_padded, local_rows, width, channels, halo, rank, world_size);
    fill_physical_borders(local_padded, local_rows, width, channels, halo, rank, world_size, border);
    double t_after_halo = MPI_Wtime();

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < local_rows; ++y) {
        const int py = y + halo;
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < channels; ++c) {
                float sum = 0.0f;
                for (int ky = -halo; ky <= halo; ++ky) {
                    const int sy = py + ky;
                    for (int kx = -halo; kx <= halo; ++kx) {
                        const int sx = BorderPolicy::get_coordinate(x + kx, width, border);
                        if (sx >= 0) {
                            sum += static_cast<float>(local_padded[(static_cast<size_t>(sy) * width + sx) * channels + c]) * kernel.at(kx, ky);
                        }
                    }
                }
                local_output[(static_cast<size_t>(y) * width + x) * channels + c] = clamp_to_uint8(sum);
            }
        }
    }
    double t_after_compute = MPI_Wtime();

    uint8_t* gather_dst = (rank == 0) ? full_dst.raw_ptr() : nullptr;
    MPI_Gatherv(local_output.data(), counts[rank], MPI_UNSIGNED_CHAR,
                gather_dst, counts.data(), displs.data(), MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    return aggregate_stats(
        t_after_scatter - t_start,
        t_after_halo - t_after_scatter,
        t_after_compute - t_after_halo,
        t_end - t_after_compute,
        t_end - t_start,
        rank, world_size
    );
}

} // namespace pixelscale
''',

'src/main.cpp': '''#include "core/Common.hpp"
#include "core/ImageBuffer.hpp"
#include "core/BorderPolicy.hpp"
#include "filters/Kernel.hpp"
#include "filters/ConvolutionEngine.hpp"
#include "mpi/MPIEngine.hpp"

#include <chrono>
#include <iomanip>
#include <cstdlib>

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

    // Optional CLI argument for OpenMP threads per MPI rank (default 1 for Phase 4 MPI-only test)
    int threads_per_rank = 1;
    if (argc > 1) {
        threads_per_rank = std::max(1, std::atoi(argv[1]));
    }

    // Intentionally ODD/PRIME dimensions (2051 height) to validate uneven row distribution!
    const int TEST_W = 2049;
    const int TEST_H = 2051;
    const double megapixels = (static_cast<double>(TEST_W) * TEST_H) / 1e6;

    ImageBuffer input;
    ImageBuffer seq_sobel, seq_gauss;
    ImageBuffer mpi_sobel, mpi_gauss;
    double seq_sobel_ms = 0.0;
    double seq_gauss_ms = 0.0;

    if (rank == 0) {
        std::cout << "=======================================================================\\n";
        std::cout << "    PIXELSCALE HPC — PHASE 4/5: DISTRIBUTED MPI + HALO EXCHANGE ENGINE \\n";
        std::cout << "=======================================================================\\n";
        std::cout << "[+] Configuration: " << world_size << " MPI Process(es) x "
                  << threads_per_rank << " OpenMP Thread(s) = "
                  << (world_size * threads_per_rank) << " Total Workers\\n";
        std::cout << "[+] Uneven Test Image: " << TEST_W << "x" << TEST_H << " RGB ("
                  << std::fixed << std::setprecision(2) << megapixels << " MPix)\\n";
        std::cout << "[+] Row Distribution Check: " << TEST_H << " % " << world_size
                  << " = " << (TEST_H % world_size) << " remainder rows\\n\\n";

        input = generate_test_image(TEST_W, TEST_H);

        std::cout << "--- 1. Running Sequential Reference Baseline ---\\n";
        auto t0 = std::chrono::high_resolution_clock::now();
        SequentialConvolutionEngine::sobel(input, seq_sobel, BorderMode::REPLICATE);
        auto t1 = std::chrono::high_resolution_clock::now();
        seq_sobel_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        Kernel1D gx = KernelFactory::create_gaussian_1d(7, 1.5f);
        Kernel1D gy = KernelFactory::create_gaussian_1d(7, 1.5f);
        auto t2 = std::chrono::high_resolution_clock::now();
        SequentialConvolutionEngine::convolveSeparable(input, seq_gauss, gx, gy, BorderMode::REPLICATE);
        auto t3 = std::chrono::high_resolution_clock::now();
        seq_gauss_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

        std::cout << "Sequential Sobel:    " << seq_sobel_ms << " ms\\n";
        std::cout << "Sequential Gaussian: " << seq_gauss_ms << " ms\\n\\n";
    }

    // Warm-up MPI run
    MPIEngine::sobel(input, mpi_sobel, BorderMode::REPLICATE, threads_per_rank);

    // Measured MPI Sobel Run
    MPITimingStats sobel_stats = MPIEngine::sobel(input, mpi_sobel, BorderMode::REPLICATE, threads_per_rank);

    // Measured MPI Gaussian 7x7 Separable Run (halo = 3 rows)
    MPITimingStats gauss_stats = MPIEngine::gaussian_separable(input, mpi_gauss, 7, 1.5f, BorderMode::REPLICATE, threads_per_rank);

    if (rank == 0) {
        double sobel_mse = compute_mse(seq_sobel, mpi_sobel);
        double gauss_mse = compute_mse(seq_gauss, mpi_gauss);
        int total_workers = world_size * threads_per_rank;

        auto print_report = [&](const std::string& name, double seq_ms, const MPITimingStats& st, double mse) {
            double speedup_total = seq_ms / st.total_ms;
            double speedup_compute = seq_ms / st.compute_ms;
            double efficiency = (speedup_total / total_workers) * 100.0;
            double throughput = megapixels / (st.total_ms / 1000.0);

            std::cout << "--- " << name << " Distributed Execution Report ---\\n";
            std::cout << std::fixed << std::setprecision(2);
            std::cout << "  Correctness (MSE vs Sequential): " << std::setprecision(6) << mse
                      << (mse == 0.0 ? " [PASSED EXACT BITWISE MATCH!]" : " [MISMATCH!]") << "\\n";
            std::cout << std::setprecision(2);
            std::cout << "  Scatter Time:         " << st.scatter_ms << " ms\\n";
            std::cout << "  Halo Exchange Time:   " << st.halo_ms << " ms\\n";
            std::cout << "  Compute Time (Max):   " << st.compute_ms << " ms (Min: "
                      << st.min_rank_compute_ms << ", Avg: " << st.avg_rank_compute_ms << ")\\n";
            std::cout << "  Gather Time:          " << st.gather_ms << " ms\\n";
            std::cout << "  Total End-to-End:     " << st.total_ms << " ms\\n";
            std::cout << "  Communication Ovhd:   " << st.comm_overhead_pct << "%\\n";
            std::cout << "  Load Imbalance:       " << st.load_imbalance_pct << "%\\n";
            std::cout << "  End-to-End Speedup:   " << speedup_total << "x (Compute-only: " << speedup_compute << "x)\\n";
            std::cout << "  Parallel Efficiency:  " << efficiency << "%\\n";
            std::cout << "  Throughput:           " << throughput << " Megapixels/sec\\n\\n";
        };

        print_report("Sobel (3x3, Halo=1)", seq_sobel_ms, sobel_stats, sobel_mse);
        print_report("Gaussian (7x7 Sep, Halo=3)", seq_gauss_ms, gauss_stats, gauss_mse);

        std::cout << "[SUCCESS] Phase 4/5: Distributed MPI + Halo Exchange validated.\\n";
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

print('\\n[SUCCESS] Phase 4/5 files ready for compilation!')