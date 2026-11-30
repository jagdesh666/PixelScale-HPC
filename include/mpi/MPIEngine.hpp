#pragma once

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
