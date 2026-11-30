#include "core/Common.hpp"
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
                std::cout << "PIXELSCALE HPC - BATCH PROCESSING COMPLETE\n"
                          << "Completed: " << bs.completed_count << " | Failed: " << bs.failed_count
                          << " | Skipped: " << bs.skipped_count << "\n"
                          << "Total Pixels: " << bs.total_megapixels << " MPix | Time: " << bs.total_wall_time_ms << " ms\n"
                          << "Throughput: " << bs.throughput_mp_sec << " MPix/s | Peak RAM: " << bs.peak_ram_mb << " MB\n";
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
                std::cout << "===============================================================\n";
                std::cout << "PIXELSCALE HPC\n";
                std::cout << "Hybrid Distributed Image Processing Framework\n\n";
                std::cout << "Execution Mode:    " << CLIParser::mode_to_string(cfg.mode) << "\n";
                std::cout << "MPI Processes:     " << world_size << "\n";
                std::cout << "OpenMP Threads:    " << cfg.omp_threads << "\n";
                std::cout << "Total Workers:     " << (world_size * cfg.omp_threads) << "\n";
                std::cout << "Partitioning:      " << CLIParser::partition_to_string(cfg.partition) << "\n";
                if (cfg.partition == PartitionStrategy::TILE_2D)
                    std::cout << "Tile Size:         " << cfg.tile_size << " x " << cfg.tile_size << "\n";
                std::cout << "Schedule Policy:   " << CLIParser::schedule_to_string(cfg.schedule) << "\n";
                std::cout << "Filter:            " << CLIParser::filter_to_string(cfg.filter) << "\n";
                std::cout << "Input Dimensions:  " << img_w << " x " << img_h << "\n";
                std::cout << "===============================================================\n";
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
            std::cout << "Processing completed.\n";
            std::cout << "Mean Execution Time: " << mean_ms << " ms (Median: " << median_ms
                      << " ms | Min: " << min_ms << " | Max: " << max_ms << ")\n";
            std::cout << "Throughput:          " << throughput << " Megapixels/sec\n";
            std::cout << "Peak RAM per Rank:   " << max_peak_ram << " MB\n";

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
        if (rank == 0) std::cerr << "[ERROR] " << ex.what() << "\n";
        MPI_Finalize();
        return 1;
    }

    MPI_Finalize();
    return 0;
}
