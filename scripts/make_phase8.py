import os

files = {
'config/default_config.json': '''{
  "execution": {
    "mode": "hybrid",
    "omp_threads": 2
  },
  "partitioning": {
    "strategy": "tile",
    "tile_size": 256,
    "schedule": "static"
  },
  "processing": {
    "filter": "sobel",
    "kernel_size": 3,
    "sigma": 1.2,
    "border_mode": "replicate"
  },
  "benchmark": {
    "enabled": false,
    "iterations": 3
  }
}
''',

'include/utils/CLIParser.hpp': '''#pragma once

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
''',

'src/utils/CLIParser.cpp': '''#include "utils/CLIParser.hpp"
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
    std::cout << "PixelScale HPC - Hybrid Distributed Image Processing & Benchmarking Framework\\n\\n"
              << "Usage: mpiexec -n <P> pixelscale_engine [OPTIONS]\\n\\n"
              << "Options:\\n"
              << "  --input <path>        Input image path\\n"
              << "  --output <path>       Output image path\\n"
              << "  --input-dir <dir>     Batch input directory\\n"
              << "  --output-dir <dir>    Batch output directory\\n"
              << "  --recursive           Scan input directory recursively\\n"
              << "  --synth <W> <H>       Generate synthetic WxH RGB workload (no disk read)\\n"
              << "  --filter <name>       sobel | gaussian | box | laplacian | sharpen | emboss\\n"
              << "  --mode <mode>         sequential | openmp | mpi | hybrid\\n"
              << "  --threads <T>         OpenMP threads per MPI rank (default: 2)\\n"
              << "  --partition <type>    row | tile (2D Cartesian)\\n"
              << "  --tile-size <N>       Tile dimensions NxN (default: 256)\\n"
              << "  --schedule <policy>   static | dynamic | guided\\n"
              << "  --border <policy>     replicate | reflect | constant\\n"
              << "  --kernel-size <K>     Odd kernel size (default: 3)\\n"
              << "  --sigma <val>         Gaussian sigma (default: 1.2)\\n"
              << "  --benchmark           Run warm-up + repeated benchmark timing\\n"
              << "  --iterations <N>      Benchmark repetitions (default: 3)\\n"
              << "  --config <file.json>  Load base configuration from JSON\\n"
              << "  --json-out <file>     Save structured benchmark metrics to JSON\\n"
              << "  --verbose             Print detailed execution logs\\n"
              << "  --help                Display this help message\\n";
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
''',

'src/main.cpp': '''#include "core/Common.hpp"
#include "core/ImageBuffer.hpp"
#include "core/BorderPolicy.hpp"
#include "core/BatchProcessor.hpp"
#include "filters/Kernel.hpp"
#include "filters/ConvolutionEngine.hpp"
#include "openmp/OpenMPEngine.hpp"
#include "mpi/MPIEngine.hpp"
#include "mpi/AdvancedMPIEngine.hpp"
#include "utils/CLIParser.hpp"
#include "utils/MemoryMonitor.hpp"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

using namespace pixelscale;
using json = nlohmann::json;

static ImageBuffer generate_synthetic(int width, int height) {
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

static void run_local_filter(const ImageBuffer& src, ImageBuffer& dst, const AppConfig& cfg, bool use_omp) {
    if (!use_omp) {
        switch (cfg.filter) {
            case FilterType::SOBEL:     SequentialConvolutionEngine::sobel(src, dst, cfg.border); break;
            case FilterType::LAPLACIAN: SequentialConvolutionEngine::laplacian(src, dst, cfg.border); break;
            case FilterType::SHARPEN:   SequentialConvolutionEngine::sharpen(src, dst, cfg.border); break;
            case FilterType::EMBOSS:    SequentialConvolutionEngine::emboss(src, dst, cfg.border); break;
            case FilterType::BOX_BLUR:  SequentialConvolutionEngine::convolve2D(src, dst, KernelFactory::create_box_blur(cfg.kernel_size), cfg.border); break;
            case FilterType::GAUSSIAN_BLUR:
            default: {
                Kernel1D kx = KernelFactory::create_gaussian_1d(cfg.kernel_size, cfg.sigma);
                Kernel1D ky = KernelFactory::create_gaussian_1d(cfg.kernel_size, cfg.sigma);
                SequentialConvolutionEngine::convolveSeparable(src, dst, kx, ky, cfg.border);
                break;
            }
        }
    } else {
        OpenMPEngine::set_num_threads(cfg.omp_threads);
        switch (cfg.filter) {
            case FilterType::SOBEL:     OpenMPEngine::sobel(src, dst, cfg.border); break;
            case FilterType::LAPLACIAN: OpenMPEngine::laplacian(src, dst, cfg.border); break;
            case FilterType::SHARPEN:   OpenMPEngine::sharpen(src, dst, cfg.border); break;
            case FilterType::EMBOSS:    OpenMPEngine::emboss(src, dst, cfg.border); break;
            case FilterType::BOX_BLUR:  OpenMPEngine::convolve2D(src, dst, KernelFactory::create_box_blur(cfg.kernel_size), cfg.border); break;
            case FilterType::GAUSSIAN_BLUR:
            default: {
                Kernel1D kx = KernelFactory::create_gaussian_1d(cfg.kernel_size, cfg.sigma);
                Kernel1D ky = KernelFactory::create_gaussian_1d(cfg.kernel_size, cfg.sigma);
                OpenMPEngine::convolveSeparable(src, dst, kx, ky, cfg.border);
                break;
            }
        }
    }
}

static MPITimingStats run_mpi_filter(const ImageBuffer& src, ImageBuffer& dst, const AppConfig& cfg) {
    int threads = (cfg.mode == ExecutionMode::MPI_ONLY) ? 1 : cfg.omp_threads;
    if (cfg.filter == FilterType::SOBEL) {
        if (cfg.partition == PartitionStrategy::TILE_2D) {
            return AdvancedMPIEngine::sobel_2d_cartesian(src, dst, cfg.border, threads, cfg.tile_size, cfg.schedule);
        } else {
            return AdvancedMPIEngine::sobel_row_comm_mode(src, dst, cfg.border, threads, CommStrategy::OVERLAPPED);
        }
    } else if (cfg.filter == FilterType::GAUSSIAN_BLUR) {
        return MPIEngine::gaussian_separable(src, dst, cfg.kernel_size, cfg.sigma, cfg.border, threads);
    } else if (cfg.filter == FilterType::BOX_BLUR) {
        return MPIEngine::convolve2D(src, dst, KernelFactory::create_box_blur(cfg.kernel_size), cfg.border, threads);
    } else if (cfg.filter == FilterType::SHARPEN) {
        return MPIEngine::convolve2D(src, dst, KernelFactory::create_sharpen(), cfg.border, threads);
    } else {
        return MPIEngine::convolve2D(src, dst, KernelFactory::create_laplacian(), cfg.border, threads);
    }
}

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    try {
        AppConfig cfg = CLIParser::parse(argc, argv);

        if (cfg.show_help) {
            if (rank == 0) CLIParser::print_help();
            MPI_Finalize();
            return 0;
        }

        // Batch Directory Processing Mode
        if (cfg.is_batch) {
            if (cfg.output_dir.empty()) cfg.output_dir = "examples/batch_output";
            BatchSummary bs = BatchProcessor::process_directory(
                cfg.input_dir, cfg.output_dir, cfg.filter, cfg.border, cfg.omp_threads, cfg.recursive, 4096.0
            );
            if (rank == 0) {
                std::cout << "PIXELSCALE HPC - BATCH PROCESSING COMPLETE\\n"
                          << "Completed: " << bs.completed_count << " | Failed: " << bs.failed_count
                          << " | Skipped: " << bs.skipped_count << "\\n"
                          << "Total Pixels: " << bs.total_megapixels << " MPix | Time: " << bs.total_wall_time_ms << " ms\\n"
                          << "Throughput: " << bs.throughput_mp_sec << " MPix/s | Peak RAM: " << bs.peak_ram_mb << " MB\\n";
                if (!cfg.json_out_path.empty()) {
                    json j;
                    j["mode"] = "Batch";
                    j["mpi_processes"] = world_size;
                    j["omp_threads"] = cfg.omp_threads;
                    j["completed"] = bs.completed_count;
                    j["failed"] = bs.failed_count;
                    j["skipped"] = bs.skipped_count;
                    j["total_megapixels"] = bs.total_megapixels;
                    j["total_time_ms"] = bs.total_wall_time_ms;
                    j["throughput_mp_sec"] = bs.throughput_mp_sec;
                    j["peak_ram_mb"] = bs.peak_ram_mb;
                    std::ofstream out(cfg.json_out_path);
                    out << j.dump(2);
                }
            }
            MPI_Finalize();
            return 0;
        }

        // Single Image or Synthetic Benchmark Mode
        ImageBuffer input, output;
        double io_load_ms = 0.0;
        double io_save_ms = 0.0;
        int img_w = 0, img_h = 0;

        if (rank == 0) {
            auto t_load0 = std::chrono::high_resolution_clock::now();
            if (!cfg.input_path.empty()) {
                input = ImageBuffer::load(cfg.input_path, false);
            } else {
                int w = (cfg.synth_width > 0) ? cfg.synth_width : 2048;
                int h = (cfg.synth_height > 0) ? cfg.synth_height : 2048;
                input = generate_synthetic(w, h);
            }
            auto t_load1 = std::chrono::high_resolution_clock::now();
            io_load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
            img_w = input.width;
            img_h = input.height;

            if (cfg.verbose || !cfg.benchmark) {
                std::cout << "===============================================================\\n";
                std::cout << "PIXELSCALE HPC\\n";
                std::cout << "Hybrid Distributed Image Processing Framework\\n\\n";
                std::cout << "Execution Mode:    " << CLIParser::mode_to_string(cfg.mode) << "\\n";
                std::cout << "MPI Processes:     " << world_size << "\\n";
                std::cout << "OpenMP Threads:    " << cfg.omp_threads << "\\n";
                std::cout << "Total Workers:     " << (world_size * cfg.omp_threads) << "\\n";
                std::cout << "Partitioning:      " << CLIParser::partition_to_string(cfg.partition) << "\\n";
                if (cfg.partition == PartitionStrategy::TILE_2D)
                    std::cout << "Tile Size:         " << cfg.tile_size << " x " << cfg.tile_size << "\\n";
                std::cout << "Schedule Policy:   " << CLIParser::schedule_to_string(cfg.schedule) << "\\n";
                std::cout << "Filter:            " << CLIParser::filter_to_string(cfg.filter) << "\\n";
                std::cout << "Input Dimensions:  " << img_w << " x " << img_h << "\\n";
                std::cout << "===============================================================\\n";
            }
        }

        int dims[2] = {img_w, img_h};
        MPI_Bcast(dims, 2, MPI_INT, 0, MPI_COMM_WORLD);
        img_w = dims[0];
        img_h = dims[1];
        double megapixels = (static_cast<double>(img_w) * img_h) / 1e6;

        // Warm-up pass if benchmarking
        int runs = cfg.benchmark ? cfg.iterations : 1;
        if (cfg.benchmark) {
            if (cfg.mode == ExecutionMode::SEQUENTIAL || cfg.mode == ExecutionMode::OPENMP_ONLY) {
                if (rank == 0) run_local_filter(input, output, cfg, cfg.mode == ExecutionMode::OPENMP_ONLY);
            } else {
                run_mpi_filter(input, output, cfg);
            }
        }

        std::vector<double> total_times, compute_times, scatter_times, halo_times, gather_times, imbalance_pcts, comm_pcts;

        for (int it = 0; it < runs; ++it) {
            if (cfg.mode == ExecutionMode::SEQUENTIAL || cfg.mode == ExecutionMode::OPENMP_ONLY) {
                if (rank == 0) {
                    auto t0 = std::chrono::high_resolution_clock::now();
                    run_local_filter(input, output, cfg, cfg.mode == ExecutionMode::OPENMP_ONLY);
                    auto t1 = std::chrono::high_resolution_clock::now();
                    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    total_times.push_back(ms);
                    compute_times.push_back(ms);
                    scatter_times.push_back(0.0);
                    halo_times.push_back(0.0);
                    gather_times.push_back(0.0);
                    imbalance_pcts.push_back(0.0);
                    comm_pcts.push_back(0.0);
                }
            } else {
                MPITimingStats st = run_mpi_filter(input, output, cfg);
                if (rank == 0) {
                    total_times.push_back(st.total_ms);
                    compute_times.push_back(st.compute_ms);
                    scatter_times.push_back(st.scatter_ms);
                    halo_times.push_back(st.halo_ms);
                    gather_times.push_back(st.gather_ms);
                    imbalance_pcts.push_back(st.load_imbalance_pct);
                    comm_pcts.push_back(st.comm_overhead_pct);
                }
            }
        }

        // Save image if output path given
        if (rank == 0 && !cfg.output_path.empty()) {
            auto ts0 = std::chrono::high_resolution_clock::now();
            output.save(cfg.output_path);
            auto ts1 = std::chrono::high_resolution_clock::now();
            io_save_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        }

        double local_peak_ram = MemoryMonitor::get_process_memory().peak_rss_mb;
        double max_peak_ram = 0.0;
        MPI_Reduce(&local_peak_ram, &max_peak_ram, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            auto calc_mean = [](const std::vector<double>& v) {
                return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
            };
            auto calc_median = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                size_t n = v.size();
                return (n % 2 == 0) ? (v[n/2 - 1] + v[n/2]) / 2.0 : v[n/2];
            };

            double mean_ms   = calc_mean(total_times);
            double median_ms = calc_median(total_times);
            double min_ms    = *std::min_element(total_times.begin(), total_times.end());
            double max_ms    = *std::max_element(total_times.begin(), total_times.end());
            double throughput = megapixels / (mean_ms / 1000.0);

            std::cout << std::fixed << std::setprecision(2);
            std::cout << "Processing completed.\\n";
            std::cout << "Mean Execution Time: " << mean_ms << " ms (Median: " << median_ms
                      << " ms | Min: " << min_ms << " | Max: " << max_ms << ")\\n";
            std::cout << "Throughput:          " << throughput << " Megapixels/sec\\n";
            std::cout << "Peak RAM per Rank:   " << max_peak_ram << " MB\\n";

            if (!cfg.json_out_path.empty()) {
                json j;
                j["mode"] = CLIParser::mode_to_string(cfg.mode);
                j["filter"] = CLIParser::filter_to_string(cfg.filter);
                j["partition"] = CLIParser::partition_to_string(cfg.partition);
                j["schedule"] = CLIParser::schedule_to_string(cfg.schedule);
                j["tile_size"] = cfg.tile_size;
                j["mpi_processes"] = world_size;
                j["omp_threads"] = cfg.omp_threads;
                j["total_workers"] = world_size * cfg.omp_threads;
                j["width"] = img_w;
                j["height"] = img_h;
                j["megapixels"] = megapixels;
                j["iterations"] = runs;
                j["mean_ms"] = mean_ms;
                j["median_ms"] = median_ms;
                j["min_ms"] = min_ms;
                j["max_ms"] = max_ms;
                j["compute_ms"] = calc_mean(compute_times);
                j["scatter_ms"] = calc_mean(scatter_times);
                j["halo_ms"] = calc_mean(halo_times);
                j["gather_ms"] = calc_mean(gather_times);
                j["comm_overhead_pct"] = calc_mean(comm_pcts);
                j["load_imbalance_pct"] = calc_mean(imbalance_pcts);
                j["throughput_mp_sec"] = throughput;
                j["peak_ram_mb"] = max_peak_ram;
                j["io_load_ms"] = io_load_ms;
                j["io_save_ms"] = io_save_ms;

                std::ofstream jf(cfg.json_out_path);
                jf << j.dump(2);
            }
        }
    } catch (const std::exception& ex) {
        if (rank == 0) std::cerr << "[ERROR] " << ex.what() << "\\n";
        MPI_Finalize();
        return 1;
    }

    MPI_Finalize();
    return 0;
}
''',

'benchmark/run_benchmarks.py': '''"""
PixelScale HPC — Automated Benchmarking, Hardware Discovery & Report Generator
Runs real experiments via the compiled C++ engine, exports CSV & JSON,
generates Pandas + Matplotlib scaling plots, and writes BENCHMARK_REPORT.md.
"""

import subprocess
import shutil
import json
import os
import sys
import platform
import ctypes
import pandas as pd
import matplotlib.pyplot as plt

ENGINE_BIN = os.path.join("build", "bin", "pixelscale_engine.exe")
MPIEXEC = shutil.which("mpiexec") or r"C:\\Program Files\\Microsoft MPI\\Bin\\mpiexec.exe"
REPORT_DIR = os.path.join("benchmark", "reports")
CHARTS_DIR = os.path.join(REPORT_DIR, "charts")
TMP_JSON = os.path.join(REPORT_DIR, "_tmp_run.json")

os.makedirs(CHARTS_DIR, exist_ok=True)

def get_hardware_info():
    ram_gb = 0.0
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        ram_gb = round(stat.ullTotalPhys / (1024**3), 2)
    except Exception:
        pass

    return {
        "os": platform.platform(),
        "processor": platform.processor(),
        "logical_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "python_version": platform.python_version()
    }

def run_experiment(label, mpi_procs, omp_threads, mode, width, height,
                   filter_name="sobel", partition="tile", tile_size=256,
                   schedule="static", iterations=3):
    cmd = [
        MPIEXEC, "-n", str(mpi_procs), ENGINE_BIN,
        "--synth", str(width), str(height),
        "--filter", filter_name,
        "--mode", mode,
        "--threads", str(omp_threads),
        "--partition", partition,
        "--tile-size", str(tile_size),
        "--schedule", schedule,
        "--benchmark",
        "--iterations", str(iterations),
        "--json-out", TMP_JSON
    ]
    print(f"[RUN] {label:<38} | {mpi_procs}P x {omp_threads}T | {width}x{height} | {partition}/{tile_size}/{schedule}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("[ERROR]", res.stderr, res.stdout)
        sys.exit(1)

    with open(TMP_JSON, "r") as f:
        data = json.load(f)
    data["experiment_label"] = label
    return data

def main():
    if not os.path.exists(ENGINE_BIN):
        print(f"[ERROR] Compiled engine not found at {ENGINE_BIN}")
        sys.exit(1)

    hw = get_hardware_info()
    print("=" * 75)
    print("  PIXELSCALE HPC — AUTOMATED BENCHMARK SUITE (REAL HARDWARE MEASUREMENTS)")
    print("=" * 75)
    print(f"OS: {hw['os']} | Logical Cores: {hw['logical_cores']} | RAM: {hw['ram_gb']} GB\\n")

    records = []

    # 1. Strong Scaling & Execution Mode Comparison (Fixed 4096 x 4096 = 16.78 MPix)
    W, H = 4096, 4096
    configs = [
        ("Sequential (1x1)",       1, 1, "sequential", "row",  256, "static"),
        ("OpenMP-Only (1x2)",      1, 2, "openmp",     "row",  256, "static"),
        ("OpenMP-Only (1x4)",      1, 4, "openmp",     "row",  256, "static"),
        ("OpenMP-Only (1x8)",      1, 8, "openmp",     "row",  256, "static"),
        ("MPI-Only Row (2x1)",     2, 1, "mpi",        "row",  256, "static"),
        ("MPI-Only Row (4x1)",     4, 1, "mpi",        "row",  256, "static"),
        ("MPI-Only 2D Tile (4x1)", 4, 1, "mpi",        "tile", 256, "static"),
        ("Hybrid Row (2x2)",       2, 2, "hybrid",     "row",  256, "static"),
        ("Hybrid Row (2x4)",       2, 4, "hybrid",     "row",  256, "static"),
        ("Hybrid Row (4x2)",       4, 2, "hybrid",     "row",  256, "static"),
        ("Hybrid 2D Tile (2x4)",   2, 4, "hybrid",     "tile", 256, "static"),
        ("Hybrid 2D Tile (4x2)",   4, 2, "hybrid",     "tile", 256, "static"),
    ]

    for lbl, p, t, m, part, tsz, sch in configs:
        rec = run_experiment(lbl, p, t, m, W, H, "sobel", part, tsz, sch, iterations=3)
        rec["suite"] = "strong_scaling"
        records.append(rec)

    # 2. Tile Size & Scheduling Sweep (Hybrid 4x2 on 4096x4096)
    for tsz in [128, 256, 512, 1024]:
        rec = run_experiment(f"Tile {tsz}x{tsz} (Static)", 4, 2, "hybrid", W, H, "sobel", "tile", tsz, "static", iterations=3)
        rec["suite"] = "tile_sweep"
        records.append(rec)

    for sch in ["dynamic", "guided"]:
        rec = run_experiment(f"Tile 256x256 ({sch.capitalize()})", 4, 2, "hybrid", W, H, "sobel", "tile", 256, sch, iterations=3)
        rec["suite"] = "schedule_sweep"
        records.append(rec)

    # 3. Weak Scaling (Constant 2.1 MPix per worker: 1x1 -> 1448x1448, 2x1 -> 2048x2048, 4x1 -> 2896x2896, 4x2 -> 4096x4096)
    weak_cases = [
        ("Weak 1 Worker (2.1 MP)",  1, 1, "sequential", "row",  1448, 1448),
        ("Weak 2 Workers (4.2 MP)", 2, 1, "mpi",        "tile", 2048, 2048),
        ("Weak 4 Workers (8.4 MP)", 4, 1, "mpi",        "tile", 2896, 2896),
        ("Weak 8 Workers (16.8 MP)",4, 2, "hybrid",     "tile", 4096, 4096),
    ]
    for lbl, p, t, m, part, ww, wh in weak_cases:
        rec = run_experiment(lbl, p, t, m, ww, wh, "sobel", part, 256, "static", iterations=3)
        rec["suite"] = "weak_scaling"
        records.append(rec)

    if os.path.exists(TMP_JSON):
        os.remove(TMP_JSON)

    df = pd.DataFrame(records)

    # Compute Speedup & Efficiency relative to 4096x4096 Sequential Baseline
    seq_time = df.loc[df["experiment_label"] == "Sequential (1x1)", "mean_ms"].values[0]
    df["speedup"] = seq_time / df["mean_ms"]
    df["efficiency_pct"] = (df["speedup"] / df["total_workers"]) * 100.0

    # Save CSV and JSON
    csv_path = os.path.join(REPORT_DIR, "benchmark_results.csv")
    json_path = os.path.join(REPORT_DIR, "benchmark_results.json")
    df.to_csv(csv_path, index=False)
    with open(json_path, "w") as jf:
        json.dump({"hardware": hw, "results": df.to_dict(orient="records")}, jf, indent=2)

    print(f"\\n[+] Exported CSV:  {csv_path}")
    print(f"[+] Exported JSON: {json_path}")

    # Generate Publication-Grade Charts
    plt.style.use("seaborn-v0_8-whitegrid")
    strong_df = df[df["suite"] == "strong_scaling"].copy()

    # Chart 1: Execution Time Comparison
    fig, ax = plt.subplots(figsize=(11, 6))
    colors = ["#475569" if m == "Sequential" else "#3b82f6" if m == "OpenMP" else "#10b981" if m == "MPI" else "#8b5cf6"
              for m in strong_df["mode"]]
    bars = ax.barh(strong_df["experiment_label"], strong_df["mean_ms"], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Execution Time (ms) — Lower is Better")
    ax.set_title("PixelScale HPC: Execution Time Across Modes (4096x4096 Sobel)")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 25, bar.get_y() + bar.get_height()/2, f"{w:.1f} ms", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "01_execution_time_comparison.png"), dpi=150)
    plt.close()

    # Chart 2: Speedup vs Total Workers
    fig, ax = plt.subplots(figsize=(9, 5.5))
    omp_df = strong_df[strong_df["mode"].isin(["Sequential", "OpenMP"])]
    mpi_row = strong_df[(strong_df["mode"].isin(["Sequential", "MPI"])) & (strong_df["partition"] == "Row")]
    hyb_tile = strong_df[strong_df["experiment_label"].isin(["Sequential (1x1)", "Hybrid 2D Tile (2x4)", "Hybrid 2D Tile (4x2)"])]
    hyb_row = strong_df[strong_df["experiment_label"].isin(["Sequential (1x1)", "Hybrid Row (2x2)", "Hybrid Row (4x2)"])]

    ax.plot([1, 2, 4, 8], [1, 2, 4, 8], "k--", alpha=0.5, label="Ideal Linear Speedup")
    ax.plot(omp_df["total_workers"], omp_df["speedup"], "o-", label="OpenMP-Only", linewidth=2)
    ax.plot(mpi_row["total_workers"], mpi_row["speedup"], "s-", label="MPI-Only (Row)", linewidth=2)
    ax.plot(hyb_row["total_workers"], hyb_row["speedup"], "^-", label="Hybrid (Row)", linewidth=2)
    ax.plot(hyb_tile["total_workers"], hyb_tile["speedup"], "D-", color="#7c3aed", label="Hybrid (2D Tile 256x256)", linewidth=2.5)
    ax.set_xlabel("Total Workers (MPI Processes x OpenMP Threads)")
    ax.set_ylabel("Speedup S(p)")
    ax.set_title("Strong Scaling: Speedup vs Worker Count (4096x4096)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "02_speedup_vs_workers.png"), dpi=150)
    plt.close()

    # Chart 3: Parallel Efficiency
    fig, ax = plt.subplots(figsize=(9, 5))
    eff_sub = strong_df[strong_df["total_workers"] > 1]
    ax.bar(eff_sub["experiment_label"], eff_sub["efficiency_pct"], color="#0ea5e9")
    ax.axhline(100, color="gray", linestyle="--", alpha=0.6)
    ax.set_ylabel("Parallel Efficiency E(p) (%)")
    ax.set_title("Parallel Efficiency Across Configurations")
    plt.xticks(rotation=35, ha="right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "03_parallel_efficiency.png"), dpi=150)
    plt.close()

    # Chart 4: Communication vs Computation Breakdown (MPI & Hybrid)
    comm_df = strong_df[strong_df["mode"].isin(["MPI", "Hybrid"])]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(comm_df["experiment_label"], comm_df["compute_ms"], label="Compute", color="#3b82f6")
    ax.bar(comm_df["experiment_label"], comm_df["scatter_ms"], bottom=comm_df["compute_ms"], label="Scatter", color="#f59e0b")
    bot2 = comm_df["compute_ms"] + comm_df["scatter_ms"]
    ax.bar(comm_df["experiment_label"], comm_df["halo_ms"], bottom=bot2, label="Halo Exchange", color="#ef4444")
    bot3 = bot2 + comm_df["halo_ms"]
    ax.bar(comm_df["experiment_label"], comm_df["gather_ms"], bottom=bot3, label="Gather", color="#10b981")
    ax.set_ylabel("Time (ms)")
    ax.set_title("Time Breakdown: Computation vs MPI Communication Overhead")
    plt.xticks(rotation=30, ha="right", fontsize=8.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "04_communication_overhead.png"), dpi=150)
    plt.close()

    # Chart 5: Tile Size & Scheduling Comparison
    tile_df = df[df["suite"].isin(["tile_sweep", "schedule_sweep"])]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(tile_df["experiment_label"], tile_df["mean_ms"], color=["#6366f1"]*4 + ["#14b8a6", "#f43f5e"])
    ax.set_ylabel("Mean Execution Time (ms)")
    ax.set_title("2D Tile Size (L2 Cache Locality) & OpenMP Scheduling (Hybrid 4x2)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "05_tile_size_and_scheduling.png"), dpi=150)
    plt.close()

    # Chart 6: Weak Scaling
    weak_df = df[df["suite"] == "weak_scaling"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(weak_df["total_workers"], weak_df["mean_ms"], "o-", color="#ec4899", linewidth=2.5)
    ax.set_ylim(0, max(weak_df["mean_ms"]) * 1.3)
    ax.set_xlabel("Total Workers (Constant 2.1 MPix/Worker)")
    ax.set_ylabel("Execution Time (ms)")
    ax.set_title("Weak Scaling Behavior (Ideal = Flat Line)")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "06_weak_scaling.png"), dpi=150)
    plt.close()

    # Generate Markdown Benchmark Report
    md_path = os.path.join(REPORT_DIR, "BENCHMARK_REPORT.md")
    with open(md_path, "w") as mf:
        mf.write("# PixelScale HPC — Automated Benchmark Report\\n\\n")
        mf.write("## Hardware & Environment\\n")
        mf.write(f"- **OS:** {hw['os']}\\n")
        mf.write(f"- **Processor:** {hw['processor']}\\n")
        mf.write(f"- **Logical Cores:** {hw['logical_cores']}\\n")
        mf.write(f"- **System RAM:** {hw['ram_gb']} GB\\n\\n")
        mf.write("## Strong Scaling Summary (4096 x 4096 Sobel Filter)\\n\\n")
        cols = ["experiment_label", "mpi_processes", "omp_threads", "mean_ms", "speedup", "efficiency_pct", "throughput_mp_sec", "comm_overhead_pct"]
        mf.write(strong_df[cols].to_markdown(index=False) + "\\n\\n")
        mf.write("## Generated Visualizations\\n")
        for img_file in sorted(os.listdir(CHARTS_DIR)):
            mf.write(f"### {img_file}\\n![{img_file}](charts/{img_file})\\n\\n")

    print(f"[+] Generated 6 Charts in: {CHARTS_DIR}")
    print(f"[+] Generated Report at:   {md_path}")
    print("\\n[SUCCESS] Phase 8 Benchmarking & Analytics complete!")

if __name__ == "__main__":
    main()
'''
}

for path, content in files.items():
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f'[CREATED/UPDATED] {path}')

print('\\n[SUCCESS] Phase 8 files ready!')