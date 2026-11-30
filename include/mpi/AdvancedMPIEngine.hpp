#pragma once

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
