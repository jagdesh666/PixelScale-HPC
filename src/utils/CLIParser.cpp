#include "utils/CLIParser.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <stdexcept>

using json = nlohmann::json;

namespace pixelscale {

static std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    return s;
}

static ExecutionMode parse_mode(const std::string& s) {
    auto v = to_lower(s);
    if (v == "sequential" || v == "seq") return ExecutionMode::SEQUENTIAL;
    if (v == "openmp" || v == "omp")     return ExecutionMode::OPENMP_ONLY;
    if (v == "mpi")                      return ExecutionMode::MPI_ONLY;
    if (v == "hybrid")                   return ExecutionMode::HYBRID;
    throw std::invalid_argument("Unknown execution mode: " + s);
}

static FilterType parse_filter(const std::string& s) {
    auto v = to_lower(s);
    if (v == "gaussian")  return FilterType::GAUSSIAN_BLUR;
    if (v == "box")       return FilterType::BOX_BLUR;
    if (v == "sobel")     return FilterType::SOBEL;
    if (v == "laplacian") return FilterType::LAPLACIAN;
    if (v == "sharpen")   return FilterType::SHARPEN;
    if (v == "emboss")    return FilterType::EMBOSS;
    throw std::invalid_argument("Unknown filter: " + s);
}

static BorderMode parse_border(const std::string& s) {
    auto v = to_lower(s);
    if (v == "replicate") return BorderMode::REPLICATE;
    if (v == "reflect")   return BorderMode::REFLECT;
    if (v == "constant")  return BorderMode::CONSTANT;
    throw std::invalid_argument("Unknown border mode: " + s);
}

static PartitionStrategy parse_partition(const std::string& s) {
    auto v = to_lower(s);
    if (v == "row")  return PartitionStrategy::ROW;
    if (v == "tile") return PartitionStrategy::TILE_2D;
    throw std::invalid_argument("Unknown partition strategy: " + s);
}

static OmpSchedulePolicy parse_schedule(const std::string& s) {
    auto v = to_lower(s);
    if (v == "static")  return OmpSchedulePolicy::STATIC;
    if (v == "dynamic") return OmpSchedulePolicy::DYNAMIC;
    if (v == "guided")  return OmpSchedulePolicy::GUIDED;
    throw std::invalid_argument("Unknown schedule policy: " + s);
}

void CLIParser::print_help() {
    std::cout << "PixelScale HPC - Hybrid Distributed Image Processing & Benchmarking Framework\n\n"
              << "Usage: mpiexec -n <P> pixelscale_engine [OPTIONS]\n\n"
              << "Options:\n"
              << "  --input <path>        Input image path\n"
              << "  --output <path>       Output image path\n"
              << "  --input-dir <dir>     Batch input directory\n"
              << "  --output-dir <dir>    Batch output directory\n"
              << "  --recursive           Scan input directory recursively\n"
              << "  --synth <W> <H>       Generate synthetic WxH RGB workload (no disk read)\n"
              << "  --filter <name>       sobel | gaussian | box | laplacian | sharpen | emboss\n"
              << "  --mode <mode>         sequential | openmp | mpi | hybrid\n"
              << "  --threads <T>         OpenMP threads per MPI rank (default: 2)\n"
              << "  --partition <type>    row | tile (2D Cartesian)\n"
              << "  --tile-size <N>       Tile dimensions NxN (default: 256)\n"
              << "  --schedule <policy>   static | dynamic | guided\n"
              << "  --border <policy>     replicate | reflect | constant\n"
              << "  --kernel-size <K>     Odd kernel size (default: 3)\n"
              << "  --sigma <val>         Gaussian sigma (default: 1.2)\n"
              << "  --benchmark           Run warm-up + repeated benchmark timing\n"
              << "  --iterations <N>      Benchmark repetitions (default: 3)\n"
              << "  --config <file.json>  Load base configuration from JSON\n"
              << "  --json-out <file>     Save structured benchmark metrics to JSON\n"
              << "  --verbose             Print detailed execution logs\n"
              << "  --help                Display this help message\n";
}

AppConfig CLIParser::parse(int argc, char** argv) {
    AppConfig cfg;

    // First pass: check for --config or --help
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            cfg.show_help = true;
            return cfg;
        }
        if (arg == "--config" && i + 1 < argc) {
            cfg.config_path = argv[++i];
            std::ifstream f(cfg.config_path);
            if (!f) throw std::runtime_error("Cannot open config file: " + cfg.config_path);
            json j;
            f >> j;
            if (j.contains("execution")) {
                if (j["execution"].contains("mode")) cfg.mode = parse_mode(j["execution"]["mode"]);
                if (j["execution"].contains("omp_threads")) cfg.omp_threads = j["execution"]["omp_threads"];
            }
            if (j.contains("partitioning")) {
                if (j["partitioning"].contains("strategy")) cfg.partition = parse_partition(j["partitioning"]["strategy"]);
                if (j["partitioning"].contains("tile_size")) cfg.tile_size = j["partitioning"]["tile_size"];
                if (j["partitioning"].contains("schedule")) cfg.schedule = parse_schedule(j["partitioning"]["schedule"]);
            }
            if (j.contains("processing")) {
                if (j["processing"].contains("filter")) cfg.filter = parse_filter(j["processing"]["filter"]);
                if (j["processing"].contains("kernel_size")) cfg.kernel_size = j["processing"]["kernel_size"];
                if (j["processing"].contains("sigma")) cfg.sigma = j["processing"]["sigma"];
                if (j["processing"].contains("border_mode")) cfg.border = parse_border(j["processing"]["border_mode"]);
            }
            if (j.contains("benchmark")) {
                if (j["benchmark"].contains("enabled")) cfg.benchmark = j["benchmark"]["enabled"];
                if (j["benchmark"].contains("iterations")) cfg.iterations = j["benchmark"]["iterations"];
            }
        }
    }

    // Second pass: CLI arguments override JSON config
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const std::string& flag) {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
            return std::string(argv[++i]);
        };

        if (arg == "--config") { ++i; continue; }
        else if (arg == "--input")       cfg.input_path = need_val(arg);
        else if (arg == "--output")      cfg.output_path = need_val(arg);
        else if (arg == "--input-dir")   { cfg.input_dir = need_val(arg); cfg.is_batch = true; }
        else if (arg == "--output-dir")  cfg.output_dir = need_val(arg);
        else if (arg == "--recursive")   cfg.recursive = true;
        else if (arg == "--filter")      cfg.filter = parse_filter(need_val(arg));
        else if (arg == "--mode")        cfg.mode = parse_mode(need_val(arg));
        else if (arg == "--threads")     cfg.omp_threads = std::max(1, std::stoi(need_val(arg)));
        else if (arg == "--partition")   cfg.partition = parse_partition(need_val(arg));
        else if (arg == "--tile-size")   cfg.tile_size = std::max(16, std::stoi(need_val(arg)));
        else if (arg == "--schedule")    cfg.schedule = parse_schedule(need_val(arg));
        else if (arg == "--border")      cfg.border = parse_border(need_val(arg));
        else if (arg == "--kernel-size") cfg.kernel_size = std::max(3, std::stoi(need_val(arg)));
        else if (arg == "--sigma")       cfg.sigma = std::stof(need_val(arg));
        else if (arg == "--benchmark")   cfg.benchmark = true;
        else if (arg == "--iterations")  cfg.iterations = std::max(1, std::stoi(need_val(arg)));
        else if (arg == "--json-out")    cfg.json_out_path = need_val(arg);
        else if (arg == "--verbose")     cfg.verbose = true;
        else if (arg == "--synth") {
            if (i + 2 >= argc) throw std::invalid_argument("--synth requires <W> <H>");
            cfg.synth_width = std::stoi(argv[++i]);
            cfg.synth_height = std::stoi(argv[++i]);
        }
        else {
            throw std::invalid_argument("Unknown CLI argument: " + arg);
        }
    }

    if (cfg.mode == ExecutionMode::SEQUENTIAL) {
        cfg.omp_threads = 1;
    }
    return cfg;
}

std::string CLIParser::mode_to_string(ExecutionMode m) {
    switch (m) {
        case ExecutionMode::SEQUENTIAL:  return "Sequential";
        case ExecutionMode::OPENMP_ONLY: return "OpenMP";
        case ExecutionMode::MPI_ONLY:    return "MPI";
        case ExecutionMode::HYBRID:      return "Hybrid";
        default: return "Unknown";
    }
}

std::string CLIParser::filter_to_string(FilterType f) {
    switch (f) {
        case FilterType::GAUSSIAN_BLUR: return "Gaussian";
        case FilterType::BOX_BLUR:      return "Box";
        case FilterType::SOBEL:         return "Sobel";
        case FilterType::LAPLACIAN:     return "Laplacian";
        case FilterType::SHARPEN:       return "Sharpen";
        case FilterType::EMBOSS:        return "Emboss";
        default: return "Custom";
    }
}

std::string CLIParser::partition_to_string(PartitionStrategy p) {
    return (p == PartitionStrategy::ROW) ? "Row" : "2D_Tiles";
}

std::string CLIParser::schedule_to_string(OmpSchedulePolicy s) {
    switch (s) {
        case OmpSchedulePolicy::STATIC:  return "Static";
        case OmpSchedulePolicy::DYNAMIC: return "Dynamic";
        case OmpSchedulePolicy::GUIDED:  return "Guided";
        default: return "Static";
    }
}

} // namespace pixelscale
