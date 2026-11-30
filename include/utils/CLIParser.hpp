#pragma once

#include "core/Common.hpp"
#include "core/BorderPolicy.hpp"
#include "mpi/AdvancedMPIEngine.hpp"
#include <string>

namespace pixelscale {

enum class PartitionStrategy {
    ROW,
    TILE_2D
};

struct AppConfig {
    ExecutionMode mode = ExecutionMode::HYBRID;
    FilterType filter = FilterType::SOBEL;
    BorderMode border = BorderMode::REPLICATE;
    PartitionStrategy partition = PartitionStrategy::TILE_2D;
    OmpSchedulePolicy schedule = OmpSchedulePolicy::STATIC;

    int omp_threads = 2;
    int tile_size = 256;
    int kernel_size = 3;
    float sigma = 1.2f;

    std::string input_path;
    std::string output_path;
    std::string input_dir;
    std::string output_dir;
    std::string config_path;
    std::string json_out_path;

    bool is_batch = false;
    bool recursive = false;
    bool benchmark = false;
    int iterations = 3;
    int synth_width = 0;
    int synth_height = 0;
    bool verbose = false;
    bool show_help = false;
};

class CLIParser {
public:
    static AppConfig parse(int argc, char** argv);
    static void print_help();
    static std::string mode_to_string(ExecutionMode m);
    static std::string filter_to_string(FilterType f);
    static std::string partition_to_string(PartitionStrategy p);
    static std::string schedule_to_string(OmpSchedulePolicy s);
};

} // namespace pixelscale
