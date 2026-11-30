#pragma once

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
