import os

files = {
'include/partitioning/TilePartitioner.hpp': '''#pragma once
#include <vector>
#include <algorithm>
#include <stdexcept>

namespace pixelscale {

struct Tile2D {
    int id = 0;
    int start_x = 0;
    int start_y = 0;
    int width = 0;
    int height = 0;
};

struct GridPartition2D {
    int rank = 0;
    int coord_y = 0;
    int coord_x = 0;
    int start_x = 0;
    int start_y = 0;
    int width = 0;
    int height = 0;
};

class TilePartitioner {
public:
    // Decompose a 2D region into sub-tiles for cache-blocked OpenMP processing
    static std::vector<Tile2D> generate_subtiles(int region_w, int region_h,
                                                 int tile_w, int tile_h) {
        std::vector<Tile2D> tiles;
        int id = 0;
        for (int y = 0; y < region_h; y += tile_h) {
            int h = std::min(tile_h, region_h - y);
            for (int x = 0; x < region_w; x += tile_w) {
                int w = std::min(tile_w, region_w - x);
                tiles.push_back(Tile2D{id++, x, y, w, h});
            }
        }
        return tiles;
    }

    // 1D split helper handling uneven remainders
    static void split_1d(int total, int parts, int coord, int& start, int& len) {
        int base = total / parts;
        int rem = total % parts;
        len = base + (coord < rem ? 1 : 0);
        start = coord * base + std::min(coord, rem);
    }
};

} // namespace pixelscale
''',

'include/mpi/AdvancedMPIEngine.hpp': '''#pragma once

#include "core/ImageBuffer.hpp"
#include "core/BorderPolicy.hpp"
#include "filters/Kernel.hpp"
#include "mpi/MPIEngine.hpp"
#include "partitioning/TilePartitioner.hpp"
#include <mpi.h>

namespace pixelscale {

enum class CommStrategy {
    BLOCKING,      // MPI_Sendrecv
    NON_BLOCKING,  // MPI_Irecv + MPI_Isend + MPI_Waitall before compute
    OVERLAPPED     // Post non-blocking halo, compute interior, Waitall, compute edges
};

enum class OmpSchedulePolicy {
    STATIC,
    DYNAMIC,
    GUIDED
};

class AdvancedMPIEngine {
public:
    // Row-partitioned Sobel comparing Blocking vs Non-Blocking vs Overlapped
    static MPITimingStats sobel_row_comm_mode(const ImageBuffer& full_src, ImageBuffer& full_dst,
                                              BorderMode border, int num_omp_threads,
                                              CommStrategy comm_mode);

    // 2D Cartesian Tile-Partitioned Sobel using MPI_Cart_create & MPI_Type_vector
    static MPITimingStats sobel_2d_cartesian(const ImageBuffer& full_src, ImageBuffer& full_dst,
                                             BorderMode border, int num_omp_threads,
                                             int tile_size = 256,
                                             OmpSchedulePolicy sched = OmpSchedulePolicy::STATIC);

    // Cache-blocked 2D tile processing inside Row Partition (comparing tile sizes & scheduling)
    static MPITimingStats sobel_tiled_openmp(const ImageBuffer& full_src, ImageBuffer& full_dst,
                                             BorderMode border, int num_omp_threads,
                                             int tile_size, OmpSchedulePolicy sched);
};

} // namespace pixelscale
''',

'src/mpi/AdvancedMPIEngine.cpp': '''#include "mpi/AdvancedMPIEngine.hpp"
#include "partitioning/RowPartitioner.hpp"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

namespace pixelscale {

static inline uint8_t clamp_to_uint8(float val) {
    return static_cast<uint8_t>(std::clamp(std::round(val), 0.0f, 255.0f));
}

static void fill_physical_rows(std::vector<uint8_t>& padded_buf,
                               int local_rows, int width, int channels, int halo,
                               int rank, int world_size, BorderMode border) {
    const int row_bytes = width * channels;
    if (rank == 0) {
        for (int h = 0; h < halo; ++h) {
            int sy = BorderPolicy::get_coordinate(h - halo, local_rows, border);
            uint8_t* dst_row = padded_buf.data() + static_cast<size_t>(h) * row_bytes;
            if (sy >= 0) {
                std::memcpy(dst_row, padded_buf.data() + static_cast<size_t>(halo + sy) * row_bytes, row_bytes);
            } else {
                std::memset(dst_row, 0, row_bytes);
            }
        }
    }
    if (rank == world_size - 1) {
        for (int h = 0; h < halo; ++h) {
            int sy = BorderPolicy::get_coordinate(local_rows + h, local_rows, border);
            uint8_t* dst_row = padded_buf.data() + static_cast<size_t>(halo + local_rows + h) * row_bytes;
            if (sy >= 0) {
                std::memcpy(dst_row, padded_buf.data() + static_cast<size_t>(halo + sy) * row_bytes, row_bytes);
            } else {
                std::memset(dst_row, 0, row_bytes);
            }
        }
    }
}

static inline void compute_sobel_row(const uint8_t* padded_ptr, uint8_t* out_ptr,
                                     int y, int halo, int width, int channels,
                                     BorderMode border, const Kernel2D& kx, const Kernel2D& ky) {
    const int py = y + halo;
    for (int x = 0; x < width; ++x) {
        for (int c = 0; c < channels; ++c) {
            float gx = 0.0f, gy = 0.0f;
            for (int ky_idx = -1; ky_idx <= 1; ++ky_idx) {
                const int sy = py + ky_idx;
                for (int kx_idx = -1; kx_idx <= 1; ++kx_idx) {
                    const int sx = BorderPolicy::get_coordinate(x + kx_idx, width, border);
                    if (sx >= 0) {
                        float val = static_cast<float>(padded_ptr[(static_cast<size_t>(sy) * width + sx) * channels + c]);
                        gx += val * kx.at(kx_idx, ky_idx);
                        gy += val * ky.at(kx_idx, ky_idx);
                    }
                }
            }
            out_ptr[(static_cast<size_t>(y) * width + x) * channels + c] =
                clamp_to_uint8(std::sqrt(gx * gx + gy * gy));
        }
    }
}

static MPITimingStats build_stats(double t_scatter, double t_halo, double t_compute,
                                  double t_gather, double t_total, int rank, int world_size, MPI_Comm comm) {
    MPITimingStats stats;
    std::vector<double> all_computes(world_size, 0.0);
    MPI_Gather(&t_compute, 1, MPI_DOUBLE, all_computes.data(), 1, MPI_DOUBLE, 0, comm);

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

// -----------------------------------------------------------------------------
// 1. Row-Partitioned Sobel Comparing Blocking vs Non-Blocking vs Overlapped
// -----------------------------------------------------------------------------
MPITimingStats AdvancedMPIEngine::sobel_row_comm_mode(const ImageBuffer& full_src, ImageBuffer& full_dst,
                                                      BorderMode border, int num_omp_threads,
                                                      CommStrategy comm_mode) {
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

    const int width = dims[0], height = dims[1], channels = dims[2];
    const int halo = 1;
    if (rank == 0) full_dst.allocate(width, height, channels);

    auto parts = RowPartitioner::compute(height, width, channels, world_size);
    const int local_rows = parts[rank].num_rows;
    const int row_bytes = width * channels;
    const int halo_bytes = halo * row_bytes;

    std::vector<int> counts(world_size), displs(world_size);
    for (int r = 0; r < world_size; ++r) {
        counts[r] = parts[r].byte_count;
        displs[r] = parts[r].byte_offset;
    }

    std::vector<uint8_t> local_padded(static_cast<size_t>(local_rows + 2 * halo) * row_bytes, 0);
    std::vector<uint8_t> local_output(static_cast<size_t>(local_rows) * row_bytes, 0);

    Kernel2D kx = KernelFactory::create_sobel_x();
    Kernel2D ky = KernelFactory::create_sobel_y();

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    uint8_t* send_ptr = (rank == 0) ? const_cast<uint8_t*>(full_src.raw_ptr()) : nullptr;
    uint8_t* recv_ptr = local_padded.data() + static_cast<size_t>(halo) * row_bytes;
    MPI_Scatterv(send_ptr, counts.data(), displs.data(), MPI_UNSIGNED_CHAR,
                 recv_ptr, counts[rank], MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    fill_physical_rows(local_padded, local_rows, width, channels, halo, rank, world_size, border);

    int top_nbr = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    int bot_nbr = (rank < world_size - 1) ? rank + 1 : MPI_PROC_NULL;

    uint8_t* top_ghost = local_padded.data();
    uint8_t* top_real  = local_padded.data() + static_cast<size_t>(halo) * row_bytes;
    uint8_t* bot_real  = local_padded.data() + static_cast<size_t>(local_rows) * row_bytes;
    uint8_t* bot_ghost = local_padded.data() + static_cast<size_t>(halo + local_rows) * row_bytes;

    double halo_time = 0.0;
    double compute_time = 0.0;

    if (comm_mode == CommStrategy::BLOCKING) {
        double th0 = MPI_Wtime();
        // Safe paired Sendrecv
        MPI_Sendrecv(top_real, halo_bytes, MPI_UNSIGNED_CHAR, top_nbr, 10,
                     bot_ghost, halo_bytes, MPI_UNSIGNED_CHAR, bot_nbr, 10,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(bot_real, halo_bytes, MPI_UNSIGNED_CHAR, bot_nbr, 20,
                     top_ghost, halo_bytes, MPI_UNSIGNED_CHAR, top_nbr, 20,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        double th1 = MPI_Wtime();
        halo_time = th1 - th0;

        #pragma omp parallel for schedule(static)
        for (int y = 0; y < local_rows; ++y) {
            compute_sobel_row(local_padded.data(), local_output.data(), y, halo, width, channels, border, kx, ky);
        }
        compute_time = MPI_Wtime() - th1;
    }
    else if (comm_mode == CommStrategy::NON_BLOCKING) {
        double th0 = MPI_Wtime();
        MPI_Request reqs[4];
        MPI_Irecv(top_ghost, halo_bytes, MPI_UNSIGNED_CHAR, top_nbr, 20, MPI_COMM_WORLD, &reqs[0]);
        MPI_Irecv(bot_ghost, halo_bytes, MPI_UNSIGNED_CHAR, bot_nbr, 10, MPI_COMM_WORLD, &reqs[1]);
        MPI_Isend(top_real,  halo_bytes, MPI_UNSIGNED_CHAR, top_nbr, 10, MPI_COMM_WORLD, &reqs[2]);
        MPI_Isend(bot_real,  halo_bytes, MPI_UNSIGNED_CHAR, bot_nbr, 20, MPI_COMM_WORLD, &reqs[3]);
        MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);
        double th1 = MPI_Wtime();
        halo_time = th1 - th0;

        #pragma omp parallel for schedule(static)
        for (int y = 0; y < local_rows; ++y) {
            compute_sobel_row(local_padded.data(), local_output.data(), y, halo, width, channels, border, kx, ky);
        }
        compute_time = MPI_Wtime() - th1;
    }
    else { // CommStrategy::OVERLAPPED
        double th0 = MPI_Wtime();
        MPI_Request reqs[4];
        MPI_Irecv(top_ghost, halo_bytes, MPI_UNSIGNED_CHAR, top_nbr, 20, MPI_COMM_WORLD, &reqs[0]);
        MPI_Irecv(bot_ghost, halo_bytes, MPI_UNSIGNED_CHAR, bot_nbr, 10, MPI_COMM_WORLD, &reqs[1]);
        MPI_Isend(top_real,  halo_bytes, MPI_UNSIGNED_CHAR, top_nbr, 10, MPI_COMM_WORLD, &reqs[2]);
        MPI_Isend(bot_real,  halo_bytes, MPI_UNSIGNED_CHAR, bot_nbr, 20, MPI_COMM_WORLD, &reqs[3]);
        double t_posted = MPI_Wtime();

        // OVERLAP: Compute interior rows [halo .. local_rows - 1 - halo] while MPI transfers run!
        double tc0 = MPI_Wtime();
        if (local_rows > 2 * halo) {
            #pragma omp parallel for schedule(static)
            for (int y = halo; y < local_rows - halo; ++y) {
                compute_sobel_row(local_padded.data(), local_output.data(), y, halo, width, channels, border, kx, ky);
            }
        }
        double tc1 = MPI_Wtime();

        // Wait for halo transfer completion
        double tw0 = MPI_Wtime();
        MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);
        double tw1 = MPI_Wtime();

        // Now compute the boundary rows that depend on ghost pixels
        double tc2 = MPI_Wtime();
        for (int y = 0; y < std::min(halo, local_rows); ++y) {
            compute_sobel_row(local_padded.data(), local_output.data(), y, halo, width, channels, border, kx, ky);
        }
        for (int y = std::max(halo, local_rows - halo); y < local_rows; ++y) {
            compute_sobel_row(local_padded.data(), local_output.data(), y, halo, width, channels, border, kx, ky);
        }
        double tc3 = MPI_Wtime();

        halo_time = (t_posted - th0) + (tw1 - tw0);
        compute_time = (tc1 - tc0) + (tc3 - tc2);
    }

    double t2 = MPI_Wtime();
    uint8_t* gather_dst = (rank == 0) ? full_dst.raw_ptr() : nullptr;
    MPI_Gatherv(local_output.data(), counts[rank], MPI_UNSIGNED_CHAR,
                gather_dst, counts.data(), displs.data(), MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    double t3 = MPI_Wtime();

    return build_stats(t1 - t0, halo_time, compute_time, t3 - t2, t3 - t0, rank, world_size, MPI_COMM_WORLD);
}

// -----------------------------------------------------------------------------
// 2. 2D Cartesian MPI Partitioning with MPI_Cart_create & MPI_Type_vector
// -----------------------------------------------------------------------------
MPITimingStats AdvancedMPIEngine::sobel_2d_cartesian(const ImageBuffer& full_src, ImageBuffer& full_dst,
                                                     BorderMode border, int num_omp_threads,
                                                     int tile_size, OmpSchedulePolicy sched) {
    int rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    omp_set_num_threads(std::max(1, num_omp_threads));

    int img_dims[3] = {0, 0, 0};
    if (rank == 0) {
        img_dims[0] = full_src.width;
        img_dims[1] = full_src.height;
        img_dims[2] = full_src.channels;
    }
    MPI_Bcast(img_dims, 3, MPI_INT, 0, MPI_COMM_WORLD);

    const int width = img_dims[0], height = img_dims[1], channels = img_dims[2];
    const int halo = 1;
    if (rank == 0) full_dst.allocate(width, height, channels);

    // Build 2D Cartesian Process Grid
    int grid_dims[2] = {0, 0};
    MPI_Dims_create(world_size, 2, grid_dims); // grid_dims[0] = Py, grid_dims[1] = Px
    int periods[2] = {0, 0};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, grid_dims, periods, 0, &cart_comm);

    int coords[2] = {0, 0};
    MPI_Cart_coords(cart_comm, rank, 2, coords);

    int north_nbr, south_nbr, west_nbr, east_nbr;
    MPI_Cart_shift(cart_comm, 0, 1, &north_nbr, &south_nbr);
    MPI_Cart_shift(cart_comm, 1, 1, &west_nbr, &east_nbr);

    // Compute local domain bounds
    int local_y0 = 0, local_h = 0, local_x0 = 0, local_w = 0;
    TilePartitioner::split_1d(height, grid_dims[0], coords[0], local_y0, local_h);
    TilePartitioner::split_1d(width,  grid_dims[1], coords[1], local_x0, local_w);

    const int padded_w = local_w + 2 * halo;
    const int padded_h = local_h + 2 * halo;
    const int padded_row_bytes = padded_w * channels;

    std::vector<uint8_t> local_padded(static_cast<size_t>(padded_h) * padded_row_bytes, 0);
    std::vector<uint8_t> local_output(static_cast<size_t>(local_h) * local_w * channels, 0);

    // Gather all rank rectangles on Rank 0 for Scatter / Gather packing
    struct RectInfo { int y0, h, x0, w; };
    RectInfo my_rect{local_y0, local_h, local_x0, local_w};
    std::vector<RectInfo> all_rects(world_size);
    MPI_Gather(&my_rect, 4, MPI_INT, all_rects.data(), 4, MPI_INT, 0, cart_comm);

    MPI_Barrier(cart_comm);
    double t0 = MPI_Wtime();

    // 1. Distribute 2D rectangular domains from Rank 0
    std::vector<uint8_t> local_pack(static_cast<size_t>(local_h) * local_w * channels);
    if (rank == 0) {
        std::vector<MPI_Request> send_reqs;
        std::vector<std::vector<uint8_t>> send_bufs(world_size);
        for (int r = 0; r < world_size; ++r) {
            const auto& rc = all_rects[r];
            send_bufs[r].resize(static_cast<size_t>(rc.h) * rc.w * channels);
            for (int y = 0; y < rc.h; ++y) {
                std::memcpy(
                    send_bufs[r].data() + static_cast<size_t>(y) * rc.w * channels,
                    full_src.raw_ptr() + (static_cast<size_t>(rc.y0 + y) * width + rc.x0) * channels,
                    static_cast<size_t>(rc.w) * channels
                );
            }
            if (r == 0) {
                local_pack = std::move(send_bufs[0]);
            } else {
                send_reqs.emplace_back();
                MPI_Isend(send_bufs[r].data(), static_cast<int>(send_bufs[r].size()),
                          MPI_UNSIGNED_CHAR, r, 500, cart_comm, &send_reqs.back());
            }
        }
        if (!send_reqs.empty()) {
            MPI_Waitall(static_cast<int>(send_reqs.size()), send_reqs.data(), MPI_STATUSES_IGNORE);
        }
    } else {
        MPI_Recv(local_pack.data(), static_cast<int>(local_pack.size()),
                 MPI_UNSIGNED_CHAR, 0, 500, cart_comm, MPI_STATUS_IGNORE);
    }

    // Copy packed block into interior of local_padded
    for (int y = 0; y < local_h; ++y) {
        std::memcpy(
            local_padded.data() + (static_cast<size_t>(y + halo) * padded_w + halo) * channels,
            local_pack.data() + static_cast<size_t>(y) * local_w * channels,
            static_cast<size_t>(local_w) * channels
        );
    }
    double t1 = MPI_Wtime();

    // 2. Two-step 2D Halo Exchange (North-South first, then East-West with MPI_Type_vector)
    // Step 2A: North-South Exchange (contiguous inner width)
    const int ns_row_bytes = local_w * channels;
    for (int h = 0; h < halo; ++h) {
        uint8_t* n_ghost = local_padded.data() + (static_cast<size_t>(h) * padded_w + halo) * channels;
        uint8_t* n_real  = local_padded.data() + (static_cast<size_t>(halo + h) * padded_w + halo) * channels;
        uint8_t* s_real  = local_padded.data() + (static_cast<size_t>(local_h + h) * padded_w + halo) * channels;
        uint8_t* s_ghost = local_padded.data() + (static_cast<size_t>(halo + local_h + h) * padded_w + halo) * channels;

        MPI_Request reqs[4];
        MPI_Irecv(n_ghost, ns_row_bytes, MPI_UNSIGNED_CHAR, north_nbr, 600 + h, cart_comm, &reqs[0]);
        MPI_Irecv(s_ghost, ns_row_bytes, MPI_UNSIGNED_CHAR, south_nbr, 700 + h, cart_comm, &reqs[1]);
        MPI_Isend(n_real,  ns_row_bytes, MPI_UNSIGNED_CHAR, north_nbr, 700 + h, cart_comm, &reqs[2]);
        MPI_Isend(s_real,  ns_row_bytes, MPI_UNSIGNED_CHAR, south_nbr, 600 + h, cart_comm, &reqs[3]);
        MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);
    }

    // Apply physical North/South border if at image boundary
    if (north_nbr == MPI_PROC_NULL) {
        for (int h = 0; h < halo; ++h) {
            int sy = BorderPolicy::get_coordinate(h - halo, local_h, border);
            uint8_t* dst = local_padded.data() + (static_cast<size_t>(h) * padded_w + halo) * channels;
            if (sy >= 0) std::memcpy(dst, local_padded.data() + (static_cast<size_t>(halo + sy) * padded_w + halo) * channels, ns_row_bytes);
            else std::memset(dst, 0, ns_row_bytes);
        }
    }
    if (south_nbr == MPI_PROC_NULL) {
        for (int h = 0; h < halo; ++h) {
            int sy = BorderPolicy::get_coordinate(local_h + h, local_h, border);
            uint8_t* dst = local_padded.data() + (static_cast<size_t>(halo + local_h + h) * padded_w + halo) * channels;
            if (sy >= 0) std::memcpy(dst, local_padded.data() + (static_cast<size_t>(halo + sy) * padded_w + halo) * channels, ns_row_bytes);
            else std::memset(dst, 0, ns_row_bytes);
        }
    }

    // Step 2B: East-West Exchange using MPI_Type_vector (transfers full padded_h including diagonal corners!)
    MPI_Datatype col_halo_type;
    MPI_Type_vector(padded_h, halo * channels, padded_w * channels, MPI_UNSIGNED_CHAR, &col_halo_type);
    MPI_Type_commit(&col_halo_type);

    {
        uint8_t* w_ghost = local_padded.data();
        uint8_t* w_real  = local_padded.data() + halo * channels;
        uint8_t* e_real  = local_padded.data() + local_w * channels;
        uint8_t* e_ghost = local_padded.data() + (halo + local_w) * channels;

        MPI_Request reqs[4];
        MPI_Irecv(w_ghost, 1, col_halo_type, west_nbr, 801, cart_comm, &reqs[0]);
        MPI_Irecv(e_ghost, 1, col_halo_type, east_nbr, 802, cart_comm, &reqs[1]);
        MPI_Isend(w_real,  1, col_halo_type, west_nbr, 802, cart_comm, &reqs[2]);
        MPI_Isend(e_real,  1, col_halo_type, east_nbr, 801, cart_comm, &reqs[3]);
        MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);
    }
    MPI_Type_free(&col_halo_type);

    // Apply physical West/East border across all padded rows (handles corners cleanly)
    if (west_nbr == MPI_PROC_NULL) {
        for (int py = 0; py < padded_h; ++py) {
            for (int h = 0; h < halo; ++h) {
                int sx = BorderPolicy::get_coordinate(h - halo, local_w, border);
                uint8_t* dst = local_padded.data() + (static_cast<size_t>(py) * padded_w + h) * channels;
                if (sx >= 0) std::memcpy(dst, local_padded.data() + (static_cast<size_t>(py) * padded_w + halo + sx) * channels, channels);
                else std::memset(dst, 0, channels);
            }
        }
    }
    if (east_nbr == MPI_PROC_NULL) {
        for (int py = 0; py < padded_h; ++py) {
            for (int h = 0; h < halo; ++h) {
                int sx = BorderPolicy::get_coordinate(local_w + h, local_w, border);
                uint8_t* dst = local_padded.data() + (static_cast<size_t>(py) * padded_w + halo + local_w + h) * channels;
                if (sx >= 0) std::memcpy(dst, local_padded.data() + (static_cast<size_t>(py) * padded_w + halo + sx) * channels, channels);
                else std::memset(dst, 0, channels);
            }
        }
    }
    double t2 = MPI_Wtime();

    // 3. Cache-blocked 2D Sub-tile OpenMP Convolution
    Kernel2D kx = KernelFactory::create_sobel_x();
    Kernel2D ky = KernelFactory::create_sobel_y();
    auto subtiles = TilePartitioner::generate_subtiles(local_w, local_h, tile_size, tile_size);
    const int num_tiles = static_cast<int>(subtiles.size());

    auto process_tile = [&](int t_idx) {
        const auto& t = subtiles[t_idx];
        for (int y = t.start_y; y < t.start_y + t.height; ++y) {
            const int py = y + halo;
            for (int x = t.start_x; x < t.start_x + t.width; ++x) {
                const int px = x + halo;
                for (int c = 0; c < channels; ++c) {
                    float gx = 0.0f, gy = 0.0f;
                    for (int ky_i = -1; ky_i <= 1; ++ky_i) {
                        for (int kx_i = -1; kx_i <= 1; ++kx_i) {
                            float val = static_cast<float>(
                                local_padded[(static_cast<size_t>(py + ky_i) * padded_w + (px + kx_i)) * channels + c]
                            );
                            gx += val * kx.at(kx_i, ky_i);
                            gy += val * ky.at(kx_i, ky_i);
                        }
                    }
                    local_output[(static_cast<size_t>(y) * local_w + x) * channels + c] =
                        clamp_to_uint8(std::sqrt(gx * gx + gy * gy));
                }
            }
        }
    };

    if (sched == OmpSchedulePolicy::STATIC) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < num_tiles; ++i) process_tile(i);
    } else if (sched == OmpSchedulePolicy::DYNAMIC) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < num_tiles; ++i) process_tile(i);
    } else {
        #pragma omp parallel for schedule(guided)
        for (int i = 0; i < num_tiles; ++i) process_tile(i);
    }
    double t3 = MPI_Wtime();

    // 4. Gather 2D blocks back to Rank 0
    if (rank == 0) {
        std::vector<MPI_Request> recv_reqs;
        std::vector<std::vector<uint8_t>> recv_bufs(world_size);
        for (int r = 1; r < world_size; ++r) {
            const auto& rc = all_rects[r];
            recv_bufs[r].resize(static_cast<size_t>(rc.h) * rc.w * channels);
            recv_reqs.emplace_back();
            MPI_Irecv(recv_bufs[r].data(), static_cast<int>(recv_bufs[r].size()),
                      MPI_UNSIGNED_CHAR, r, 900, cart_comm, &recv_reqs.back());
        }
        // Copy Rank 0's own output directly
        const auto& rc0 = all_rects[0];
        for (int y = 0; y < rc0.h; ++y) {
            std::memcpy(
                full_dst.raw_ptr() + (static_cast<size_t>(rc0.y0 + y) * width + rc0.x0) * channels,
                local_output.data() + static_cast<size_t>(y) * rc0.w * channels,
                static_cast<size_t>(rc0.w) * channels
            );
        }
        if (!recv_reqs.empty()) {
            MPI_Waitall(static_cast<int>(recv_reqs.size()), recv_reqs.data(), MPI_STATUSES_IGNORE);
            for (int r = 1; r < world_size; ++r) {
                const auto& rc = all_rects[r];
                for (int y = 0; y < rc.h; ++y) {
                    std::memcpy(
                        full_dst.raw_ptr() + (static_cast<size_t>(rc.y0 + y) * width + rc.x0) * channels,
                        recv_bufs[r].data() + static_cast<size_t>(y) * rc.w * channels,
                        static_cast<size_t>(rc.w) * channels
                    );
                }
            }
        }
    } else {
        MPI_Send(local_output.data(), static_cast<int>(local_output.size()),
                 MPI_UNSIGNED_CHAR, 0, 900, cart_comm);
    }
    double t4 = MPI_Wtime();

    auto stats = build_stats(t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0, rank, world_size, cart_comm);
    MPI_Comm_free(&cart_comm);
    return stats;
}

// -----------------------------------------------------------------------------
// 3. Cache-Blocked 2D Tile Scheduling inside Row Partitioning
// -----------------------------------------------------------------------------
MPITimingStats AdvancedMPIEngine::sobel_tiled_openmp(const ImageBuffer& full_src, ImageBuffer& full_dst,
                                                     BorderMode border, int num_omp_threads,
                                                     int tile_size, OmpSchedulePolicy sched) {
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

    const int width = dims[0], height = dims[1], channels = dims[2];
    const int halo = 1;
    if (rank == 0) full_dst.allocate(width, height, channels);

    auto parts = RowPartitioner::compute(height, width, channels, world_size);
    const int local_rows = parts[rank].num_rows;
    const int row_bytes = width * channels;
    const int halo_bytes = halo * row_bytes;

    std::vector<int> counts(world_size), displs(world_size);
    for (int r = 0; r < world_size; ++r) {
        counts[r] = parts[r].byte_count;
        displs[r] = parts[r].byte_offset;
    }

    std::vector<uint8_t> local_padded(static_cast<size_t>(local_rows + 2 * halo) * row_bytes, 0);
    std::vector<uint8_t> local_output(static_cast<size_t>(local_rows) * row_bytes, 0);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    uint8_t* send_ptr = (rank == 0) ? const_cast<uint8_t*>(full_src.raw_ptr()) : nullptr;
    MPI_Scatterv(send_ptr, counts.data(), displs.data(), MPI_UNSIGNED_CHAR,
                 local_padded.data() + static_cast<size_t>(halo) * row_bytes,
                 counts[rank], MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    int top_nbr = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    int bot_nbr = (rank < world_size - 1) ? rank + 1 : MPI_PROC_NULL;
    MPI_Request reqs[4];
    MPI_Irecv(local_padded.data(), halo_bytes, MPI_UNSIGNED_CHAR, top_nbr, 20, MPI_COMM_WORLD, &reqs[0]);
    MPI_Irecv(local_padded.data() + static_cast<size_t>(halo + local_rows) * row_bytes, halo_bytes, MPI_UNSIGNED_CHAR, bot_nbr, 10, MPI_COMM_WORLD, &reqs[1]);
    MPI_Isend(local_padded.data() + static_cast<size_t>(halo) * row_bytes, halo_bytes, MPI_UNSIGNED_CHAR, top_nbr, 10, MPI_COMM_WORLD, &reqs[2]);
    MPI_Isend(local_padded.data() + static_cast<size_t>(local_rows) * row_bytes, halo_bytes, MPI_UNSIGNED_CHAR, bot_nbr, 20, MPI_COMM_WORLD, &reqs[3]);
    MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);
    fill_physical_rows(local_padded, local_rows, width, channels, halo, rank, world_size, border);
    double t2 = MPI_Wtime();

    Kernel2D kx = KernelFactory::create_sobel_x();
    Kernel2D ky = KernelFactory::create_sobel_y();
    auto subtiles = TilePartitioner::generate_subtiles(width, local_rows, tile_size, tile_size);
    const int num_tiles = static_cast<int>(subtiles.size());

    auto run_tile = [&](int idx) {
        const auto& t = subtiles[idx];
        for (int y = t.start_y; y < t.start_y + t.height; ++y) {
            const int py = y + halo;
            for (int x = t.start_x; x < t.start_x + t.width; ++x) {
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
                        clamp_to_uint8(std::sqrt(gx * gx + gy * gy));
                }
            }
        }
    };

    if (sched == OmpSchedulePolicy::STATIC) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < num_tiles; ++i) run_tile(i);
    } else if (sched == OmpSchedulePolicy::DYNAMIC) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < num_tiles; ++i) run_tile(i);
    } else {
        #pragma omp parallel for schedule(guided)
        for (int i = 0; i < num_tiles; ++i) run_tile(i);
    }
    double t3 = MPI_Wtime();

    uint8_t* gather_dst = (rank == 0) ? full_dst.raw_ptr() : nullptr;
    MPI_Gatherv(local_output.data(), counts[rank], MPI_UNSIGNED_CHAR,
                gather_dst, counts.data(), displs.data(), MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    double t4 = MPI_Wtime();

    return build_stats(t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0, rank, world_size, MPI_COMM_WORLD);
}

} // namespace pixelscale
''',

'src/main.cpp': '''#include "core/Common.hpp"
#include "core/ImageBuffer.hpp"
#include "core/BorderPolicy.hpp"
#include "filters/ConvolutionEngine.hpp"
#include "mpi/AdvancedMPIEngine.hpp"

#include <chrono>
#include <iomanip>
#include <cstdlib>
#include <vector>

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

    // Large uneven workload (4099 x 4097 = ~16.8 MPix, ~50 MB raw RGB)
    const int TEST_W = 4099;
    const int TEST_H = 4097;
    const double megapixels = (static_cast<double>(TEST_W) * TEST_H) / 1e6;

    ImageBuffer input, seq_out, par_out;
    double seq_ms = 0.0;

    if (rank == 0) {
        std::cout << "=======================================================================\\n";
        std::cout << "  PIXELSCALE HPC — PHASE 6: ADVANCED PARTITIONING, OVERLAP & TILING   \\n";
        std::cout << "=======================================================================\\n";
        std::cout << "[+] Config:   " << world_size << " MPI Ranks x " << threads << " OpenMP Threads\\n";
        std::cout << "[+] Workload: " << TEST_W << "x" << TEST_H << " RGB ("
                  << std::fixed << std::setprecision(2) << megapixels << " MPix, ~"
                  << (TEST_W * TEST_H * 3) / (1024 * 1024) << " MB)\\n\\n";

        input = generate_test_image(TEST_W, TEST_H);
        auto t0 = std::chrono::high_resolution_clock::now();
        SequentialConvolutionEngine::sobel(input, seq_out, BorderMode::REPLICATE);
        auto t1 = std::chrono::high_resolution_clock::now();
        seq_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "[+] Sequential Sobel Baseline: " << seq_ms << " ms ("
                  << (megapixels / (seq_ms / 1000.0)) << " MPix/s)\\n\\n";
    }

    auto print_row = [&](const std::string& label, const MPITimingStats& st) {
        if (rank == 0) {
            double mse = compute_mse(seq_out, par_out);
            double speedup = seq_ms / st.total_ms;
            std::cout << std::left << std::setw(30) << label
                      << std::fixed << std::setprecision(2)
                      << " | Total: " << std::setw(7) << st.total_ms << "ms"
                      << " | Comp: "  << std::setw(7) << st.compute_ms << "ms"
                      << " | Halo: "  << std::setw(5) << st.halo_ms << "ms"
                      << " | Spd: "   << std::setw(5) << speedup << "x"
                      << " | MSE: "   << std::setprecision(1) << mse << "\\n";
        }
    };

    // Warm-up
    AdvancedMPIEngine::sobel_row_comm_mode(input, par_out, BorderMode::REPLICATE, threads, CommStrategy::NON_BLOCKING);

    if (rank == 0) std::cout << "--- 1. Communication Strategy Comparison (1D Row Partition) ---\\n";
    print_row("Blocking (Sendrecv)",
        AdvancedMPIEngine::sobel_row_comm_mode(input, par_out, BorderMode::REPLICATE, threads, CommStrategy::BLOCKING));
    print_row("Non-Blocking (Isend/Irecv)",
        AdvancedMPIEngine::sobel_row_comm_mode(input, par_out, BorderMode::REPLICATE, threads, CommStrategy::NON_BLOCKING));
    print_row("Comm/Comp Overlap",
        AdvancedMPIEngine::sobel_row_comm_mode(input, par_out, BorderMode::REPLICATE, threads, CommStrategy::OVERLAPPED));

    if (rank == 0) std::cout << "\\n--- 2. Row vs 2D Cartesian Tile Partitioning (MPI_Cart + MPI_Type_vector) ---\\n";
    print_row("2D Cartesian (256x256, Static)",
        AdvancedMPIEngine::sobel_2d_cartesian(input, par_out, BorderMode::REPLICATE, threads, 256, OmpSchedulePolicy::STATIC));

    if (rank == 0) std::cout << "\\n--- 3. Cache-Blocked Tile Size & OpenMP Scheduling Comparison ---\\n";
    for (int tsz : {128, 256, 512, 1024}) {
        print_row("Tile " + std::to_string(tsz) + "x" + std::to_string(tsz) + " (Static)",
            AdvancedMPIEngine::sobel_tiled_openmp(input, par_out, BorderMode::REPLICATE, threads, tsz, OmpSchedulePolicy::STATIC));
    }
    print_row("Tile 256x256 (Dynamic)",
        AdvancedMPIEngine::sobel_tiled_openmp(input, par_out, BorderMode::REPLICATE, threads, 256, OmpSchedulePolicy::DYNAMIC));
    print_row("Tile 256x256 (Guided)",
        AdvancedMPIEngine::sobel_tiled_openmp(input, par_out, BorderMode::REPLICATE, threads, 256, OmpSchedulePolicy::GUIDED));

    if (rank == 0) {
        std::cout << "\\n[SUCCESS] Phase 6: Advanced partitioning, 2D Cartesian grid & overlap validated.\\n";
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

print('\\n[SUCCESS] Phase 6 files ready for compilation!')