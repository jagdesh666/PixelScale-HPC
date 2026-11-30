#include "core/BatchProcessor.hpp"
#include "core/ImageBuffer.hpp"
#include "openmp/OpenMPEngine.hpp"
#include "filters/Kernel.hpp"
#include "utils/MemoryMonitor.hpp"

#include <mpi.h>
#include <filesystem>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <iostream>
#include <cstring>

namespace fs = std::filesystem;

namespace pixelscale {

static bool is_supported_image(const fs::path& p) {
    if (!p.has_extension()) return false;
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".tiff");
}

static BatchItemResult process_single_file(const std::string& in_path,
                                           const std::string& out_path,
                                           FilterType filter,
                                           BorderMode border,
                                           int omp_threads,
                                           int rank,
                                           double max_ram_mb) {
    BatchItemResult res;
    res.filename = fs::path(in_path).filename().string();
    res.worker_rank = rank;

    auto t0 = std::chrono::high_resolution_clock::now();
    try {
        // Guard against extreme memory pressure
        if (!MemoryMonitor::check_memory_budget(10 * 1024 * 1024, max_ram_mb)) {
            throw std::runtime_error("Memory limit exceeded before loading image.");
        }

        ImageBuffer src = ImageBuffer::load(in_path, false);
        res.width = src.width;
        res.height = src.height;

        size_t est_output_bytes = src.total_bytes() * 2;
        if (!MemoryMonitor::check_memory_budget(est_output_bytes, max_ram_mb)) {
            throw std::runtime_error("Image exceeds configured per-process RAM budget.");
        }

        ImageBuffer dst;
        OpenMPEngine::set_num_threads(omp_threads);

        switch (filter) {
            case FilterType::SOBEL:
                OpenMPEngine::sobel(src, dst, border);
                break;
            case FilterType::GAUSSIAN_BLUR: {
                Kernel1D kx = KernelFactory::create_gaussian_1d(5, 1.2f);
                Kernel1D ky = KernelFactory::create_gaussian_1d(5, 1.2f);
                OpenMPEngine::convolveSeparable(src, dst, kx, ky, border);
                break;
            }
            case FilterType::LAPLACIAN:
                OpenMPEngine::laplacian(src, dst, border);
                break;
            case FilterType::SHARPEN:
                OpenMPEngine::sharpen(src, dst, border);
                break;
            case FilterType::EMBOSS:
                OpenMPEngine::emboss(src, dst, border);
                break;
            case FilterType::BOX_BLUR:
            default: {
                Kernel2D k = KernelFactory::create_box_blur(5);
                OpenMPEngine::convolve2D(src, dst, k, border);
                break;
            }
        }

        dst.save(out_path);
        res.success = true;
    } catch (const std::exception& e) {
        res.success = false;
        res.error_msg = e.what();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

BatchSummary BatchProcessor::process_directory(const std::string& input_dir,
                                               const std::string& output_dir,
                                               FilterType filter,
                                               BorderMode border,
                                               int omp_threads_per_rank,
                                               bool recursive,
                                               double max_ram_limit_mb) {
    int rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    BatchSummary summary;
    std::vector<std::string> input_files;
    std::vector<std::string> output_files;

    if (rank == 0) {
        fs::create_directories(output_dir);
        auto scan_file = [&](const fs::directory_entry& entry) {
            if (!entry.is_regular_file()) return;
            if (is_supported_image(entry.path())) {
                input_files.push_back(entry.path().string());
                // Guarantee unique non-overwriting output filenames using relative path hash or stem
                std::string stem = entry.path().stem().string();
                std::string out_name = "filtered_" + std::to_string(input_files.size()) + "_" + stem + ".png";
                output_files.push_back((fs::path(output_dir) / out_name).string());
            } else {
                summary.skipped_count++;
            }
        };

        if (recursive) {
            for (const auto& entry : fs::recursive_directory_iterator(input_dir)) scan_file(entry);
        } else {
            for (const auto& entry : fs::directory_iterator(input_dir)) scan_file(entry);
        }
        summary.total_files_found = static_cast<int>(input_files.size());
    }

    int total_tasks = summary.total_files_found;
    MPI_Bcast(&total_tasks, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    constexpr int TAG_TASK = 1001;
    constexpr int TAG_STOP = 1002;
    constexpr int TAG_RESULT = 1003;

    struct WireResult {
        int task_idx;
        int success;
        int width;
        int height;
        int worker_rank;
        double time_ms;
        char err[128];
    };

    if (world_size == 1) {
        // Single-process execution (OpenMP inside)
        for (int i = 0; i < total_tasks; ++i) {
            BatchItemResult r = process_single_file(input_files[i], output_files[i],
                                                    filter, border, omp_threads_per_rank, 0, max_ram_limit_mb);
            summary.items.push_back(r);
        }
    } else {
        // Dynamic Distributed Master-Worker Queue
        if (rank == 0) {
            int next_task = 0;
            int active_workers = world_size - 1;

            // Dispatch initial job to each worker rank (1 .. world_size-1)
            for (int w = 1; w < world_size; ++w) {
                if (next_task < total_tasks) {
                    int idx = next_task++;
                    MPI_Send(&idx, 1, MPI_INT, w, TAG_TASK, MPI_COMM_WORLD);
                    int in_len = static_cast<int>(input_files[idx].size());
                    int out_len = static_cast<int>(output_files[idx].size());
                    MPI_Send(&in_len, 1, MPI_INT, w, TAG_TASK, MPI_COMM_WORLD);
                    MPI_Send(const_cast<char*>(input_files[idx].data()), in_len, MPI_CHAR, w, TAG_TASK, MPI_COMM_WORLD);
                    MPI_Send(&out_len, 1, MPI_INT, w, TAG_TASK, MPI_COMM_WORLD);
                    MPI_Send(const_cast<char*>(output_files[idx].data()), out_len, MPI_CHAR, w, TAG_TASK, MPI_COMM_WORLD);
                } else {
                    int stop_signal = -1;
                    MPI_Send(&stop_signal, 1, MPI_INT, w, TAG_STOP, MPI_COMM_WORLD);
                    active_workers--;
                }
            }

            // Dynamically listen for completed tasks and assign next task immediately
            while (active_workers > 0) {
                WireResult wr{};
                MPI_Status status;
                MPI_Recv(&wr, sizeof(WireResult), MPI_BYTE, MPI_ANY_SOURCE, TAG_RESULT, MPI_COMM_WORLD, &status);
                int w = status.MPI_SOURCE;

                BatchItemResult item;
                item.filename = fs::path(input_files[wr.task_idx]).filename().string();
                item.success = (wr.success == 1);
                item.width = wr.width;
                item.height = wr.height;
                item.worker_rank = wr.worker_rank;
                item.time_ms = wr.time_ms;
                item.error_msg = std::string(wr.err);
                summary.items.push_back(item);

                if (next_task < total_tasks) {
                    int idx = next_task++;
                    MPI_Send(&idx, 1, MPI_INT, w, TAG_TASK, MPI_COMM_WORLD);
                    int in_len = static_cast<int>(input_files[idx].size());
                    int out_len = static_cast<int>(output_files[idx].size());
                    MPI_Send(&in_len, 1, MPI_INT, w, TAG_TASK, MPI_COMM_WORLD);
                    MPI_Send(const_cast<char*>(input_files[idx].data()), in_len, MPI_CHAR, w, TAG_TASK, MPI_COMM_WORLD);
                    MPI_Send(&out_len, 1, MPI_INT, w, TAG_TASK, MPI_COMM_WORLD);
                    MPI_Send(const_cast<char*>(output_files[idx].data()), out_len, MPI_CHAR, w, TAG_TASK, MPI_COMM_WORLD);
                } else {
                    int stop_signal = -1;
                    MPI_Send(&stop_signal, 1, MPI_INT, w, TAG_STOP, MPI_COMM_WORLD);
                    active_workers--;
                }
            }
        } else {
            // Worker ranks execute loop until TAG_STOP received
            while (true) {
                int idx = -1;
                MPI_Status status;
                MPI_Recv(&idx, 1, MPI_INT, 0, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
                if (status.MPI_TAG == TAG_STOP || idx < 0) break;

                int in_len = 0, out_len = 0;
                MPI_Recv(&in_len, 1, MPI_INT, 0, TAG_TASK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                std::string in_path(in_len, '\0');
                MPI_Recv(in_path.data(), in_len, MPI_CHAR, 0, TAG_TASK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                MPI_Recv(&out_len, 1, MPI_INT, 0, TAG_TASK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                std::string out_path(out_len, '\0');
                MPI_Recv(out_path.data(), out_len, MPI_CHAR, 0, TAG_TASK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                BatchItemResult r = process_single_file(in_path, out_path, filter, border,
                                                        omp_threads_per_rank, rank, max_ram_limit_mb);
                WireResult wr{};
                wr.task_idx = idx;
                wr.success = r.success ? 1 : 0;
                wr.width = r.width;
                wr.height = r.height;
                wr.worker_rank = rank;
                wr.time_ms = r.time_ms;
                std::strncpy(wr.err, r.error_msg.c_str(), sizeof(wr.err) - 1);

                MPI_Send(&wr, sizeof(WireResult), MPI_BYTE, 0, TAG_RESULT, MPI_COMM_WORLD);
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    double local_peak = MemoryMonitor::get_process_memory().peak_rss_mb;
    double max_peak = 0.0;
    MPI_Reduce(&local_peak, &max_peak, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        summary.total_wall_time_ms = (t_end - t_start) * 1000.0;
        summary.peak_ram_mb = max_peak;
        double total_pixels = 0.0;
        for (const auto& it : summary.items) {
            if (it.success) {
                summary.completed_count++;
                total_pixels += static_cast<double>(it.width) * it.height;
            } else {
                summary.failed_count++;
            }
        }
        summary.total_megapixels = total_pixels / 1e6;
        if (summary.total_wall_time_ms > 0.0) {
            summary.throughput_mp_sec = summary.total_megapixels / (summary.total_wall_time_ms / 1000.0);
        }
    }
    return summary;
}

} // namespace pixelscale
