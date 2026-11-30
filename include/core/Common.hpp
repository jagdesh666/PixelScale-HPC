#pragma once

#include <iostream>
#include <vector>
#include <string>
#include <memory>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <iomanip>

// MPI Header
#include <mpi.h>

// OpenMP Header
#ifdef _OPENMP
#include <omp.h>
#endif

namespace pixelscale {

enum class ExecutionMode {
    SEQUENTIAL,
    OPENMP_ONLY,
    MPI_ONLY,
    HYBRID
};

enum class FilterType {
    GAUSSIAN_BLUR,
    BOX_BLUR,
    SOBEL,
    LAPLACIAN,
    SHARPEN,
    EMBOSS,
    CUSTOM
};

struct ExecutionConfig {
    ExecutionMode mode = ExecutionMode::SEQUENTIAL;
    FilterType filter = FilterType::SOBEL;
    int mpi_processes = 1;
    int omp_threads = 1;
    int kernel_size = 3;
    float sigma = 1.0f;
    std::string input_path;
    std::string output_path;
    bool benchmark_mode = false;
    int iterations = 1;
};

} // namespace pixelscale