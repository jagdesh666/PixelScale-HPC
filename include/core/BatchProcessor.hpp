#pragma once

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
