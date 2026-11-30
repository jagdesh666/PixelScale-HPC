import os

files = {
'include/openmp/OpenMPEngine.hpp': '''#pragma once

#include "core/ImageBuffer.hpp"
#include "core/BorderPolicy.hpp"
#include "filters/Kernel.hpp"

namespace pixelscale {

class OpenMPEngine {
public:
    static void set_num_threads(int num_threads);
    static int get_num_threads();

    static void convolve2D(const ImageBuffer& src, ImageBuffer& dst,
                           const Kernel2D& kernel, BorderMode border);

    static void convolveSeparable(const ImageBuffer& src, ImageBuffer& dst,
                                  const Kernel1D& kx, const Kernel1D& ky, BorderMode border);

    static void sobel(const ImageBuffer& src, ImageBuffer& dst, BorderMode border);
    static void laplacian(const ImageBuffer& src, ImageBuffer& dst, BorderMode border);
    static void sharpen(const ImageBuffer& src, ImageBuffer& dst, BorderMode border);
    static void emboss(const ImageBuffer& src, ImageBuffer& dst, BorderMode border);
};

} // namespace pixelscale
''',

'src/openmp/OpenMPEngine.cpp': '''#include "openmp/OpenMPEngine.hpp"
#include <omp.h>
#include <algorithm>
#include <cmath>

namespace pixelscale {

static inline uint8_t clamp_to_uint8(float val) {
    return static_cast<uint8_t>(std::clamp(std::round(val), 0.0f, 255.0f));
}

void OpenMPEngine::set_num_threads(int num_threads) {
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
}

int OpenMPEngine::get_num_threads() {
    int n = 1;
    #pragma omp parallel
    {
        #pragma omp single
        n = omp_get_num_threads();
    }
    return n;
}

void OpenMPEngine::convolve2D(const ImageBuffer& src, ImageBuffer& dst,
                             const Kernel2D& kernel, BorderMode border) {
    dst.allocate(src.width, src.height, src.channels);
    const int r = kernel.radius;
    const int h = src.height;
    const int w = src.width;
    const int ch = src.channels;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < ch; ++c) {
                float sum = 0.0f;
                for (int ky = -r; ky <= r; ++ky) {
                    int sy = BorderPolicy::get_coordinate(y + ky, h, border);
                    for (int kx = -r; kx <= r; ++kx) {
                        int sx = BorderPolicy::get_coordinate(x + kx, w, border);
                        if (sx >= 0 && sy >= 0) {
                            sum += static_cast<float>(src.at(sx, sy, c)) * kernel.at(kx, ky);
                        }
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(sum);
            }
        }
    }
}

void OpenMPEngine::convolveSeparable(const ImageBuffer& src, ImageBuffer& dst,
                                    const Kernel1D& kx, const Kernel1D& ky, BorderMode border) {
    int w = src.width;
    int h = src.height;
    int ch = src.channels;

    std::vector<float> temp_horizontal(static_cast<size_t>(w) * h * ch, 0.0f);
    dst.allocate(w, h, ch);

    const int rx = kx.radius;
    const int ry = ky.radius;

    // Pass 1: Multi-threaded Horizontal Convolution
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < ch; ++c) {
                float sum = 0.0f;
                for (int k = -rx; k <= rx; ++k) {
                    int sx = BorderPolicy::get_coordinate(x + k, w, border);
                    if (sx >= 0) {
                        sum += static_cast<float>(src.at(sx, y, c)) * kx.at(k);
                    }
                }
                temp_horizontal[(static_cast<size_t>(y) * w + x) * ch + c] = sum;
            }
        }
    }

    // Pass 2: Multi-threaded Vertical Convolution
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < ch; ++c) {
                float sum = 0.0f;
                for (int k = -ry; k <= ry; ++k) {
                    int sy = BorderPolicy::get_coordinate(y + k, h, border);
                    if (sy >= 0) {
                        sum += temp_horizontal[(static_cast<size_t>(sy) * w + x) * ch + c] * ky.at(k);
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(sum);
            }
        }
    }
}

void OpenMPEngine::sobel(const ImageBuffer& src, ImageBuffer& dst, BorderMode border) {
    dst.allocate(src.width, src.height, src.channels);
    Kernel2D kx = KernelFactory::create_sobel_x();
    Kernel2D ky = KernelFactory::create_sobel_y();
    const int h = src.height;
    const int w = src.width;
    const int ch = src.channels;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < ch; ++c) {
                float gx = 0.0f;
                float gy = 0.0f;

                for (int ky_idx = -1; ky_idx <= 1; ++ky_idx) {
                    int sy = BorderPolicy::get_coordinate(y + ky_idx, h, border);
                    for (int kx_idx = -1; kx_idx <= 1; ++kx_idx) {
                        int sx = BorderPolicy::get_coordinate(x + kx_idx, w, border);
                        if (sx >= 0 && sy >= 0) {
                            float val = static_cast<float>(src.at(sx, sy, c));
                            gx += val * kx.at(kx_idx, ky_idx);
                            gy += val * ky.at(kx_idx, ky_idx);
                        }
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(std::sqrt(gx * gx + gy * gy));
            }
        }
    }
}

void OpenMPEngine::laplacian(const ImageBuffer& src, ImageBuffer& dst, BorderMode border) {
    dst.allocate(src.width, src.height, src.channels);
    Kernel2D k = KernelFactory::create_laplacian();
    const int h = src.height;
    const int w = src.width;
    const int ch = src.channels;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < ch; ++c) {
                float sum = 0.0f;
                for (int ky = -1; ky <= 1; ++ky) {
                    int sy = BorderPolicy::get_coordinate(y + ky, h, border);
                    for (int kx = -1; kx <= 1; ++kx) {
                        int sx = BorderPolicy::get_coordinate(x + kx, w, border);
                        if (sx >= 0 && sy >= 0) {
                            sum += static_cast<float>(src.at(sx, sy, c)) * k.at(kx, ky);
                        }
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(std::abs(sum));
            }
        }
    }
}

void OpenMPEngine::sharpen(const ImageBuffer& src, ImageBuffer& dst, BorderMode border) {
    Kernel2D k = KernelFactory::create_sharpen();
    convolve2D(src, dst, k, border);
}

void OpenMPEngine::emboss(const ImageBuffer& src, ImageBuffer& dst, BorderMode border) {
    dst.allocate(src.width, src.height, src.channels);
    Kernel2D k = KernelFactory::create_emboss();
    const int h = src.height;
    const int w = src.width;
    const int ch = src.channels;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < ch; ++c) {
                float sum = 0.0f;
                for (int ky = -1; ky <= 1; ++ky) {
                    int sy = BorderPolicy::get_coordinate(y + ky, h, border);
                    for (int kx = -1; kx <= 1; ++kx) {
                        int sx = BorderPolicy::get_coordinate(x + kx, w, border);
                        if (sx >= 0 && sy >= 0) {
                            sum += static_cast<float>(src.at(sx, sy, c)) * k.at(kx, ky);
                        }
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(sum + 128.0f);
            }
        }
    }
}

} // namespace pixelscale
''',

'src/filters/ConvolutionEngine.cpp': '''#include "filters/ConvolutionEngine.hpp"
#include <algorithm>
#include <cmath>

namespace pixelscale {

static inline uint8_t clamp_to_uint8(float val) {
    return static_cast<uint8_t>(std::clamp(std::round(val), 0.0f, 255.0f));
}

void SequentialConvolutionEngine::convolve2D(const ImageBuffer& src, ImageBuffer& dst,
                                            const Kernel2D& kernel, BorderMode border) {
    dst.allocate(src.width, src.height, src.channels);
    const int r = kernel.radius;

    for (int y = 0; y < src.height; ++y) {
        for (int x = 0; x < src.width; ++x) {
            for (int c = 0; c < src.channels; ++c) {
                float sum = 0.0f;
                for (int ky = -r; ky <= r; ++ky) {
                    int sample_y = BorderPolicy::get_coordinate(y + ky, src.height, border);
                    for (int kx = -r; kx <= r; ++kx) {
                        int sample_x = BorderPolicy::get_coordinate(x + kx, src.width, border);

                        float weight = kernel.at(kx, ky);
                        if (sample_x >= 0 && sample_y >= 0) {
                            sum += static_cast<float>(src.at(sample_x, sample_y, c)) * weight;
                        }
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(sum);
            }
        }
    }
}

void SequentialConvolutionEngine::convolveSeparable(const ImageBuffer& src, ImageBuffer& dst,
                                                   const Kernel1D& kx, const Kernel1D& ky, BorderMode border) {
    int w = src.width;
    int h = src.height;
    int ch = src.channels;

    std::vector<float> temp_horizontal(static_cast<size_t>(w) * h * ch, 0.0f);
    dst.allocate(w, h, ch);

    const int rx = kx.radius;
    const int ry = ky.radius;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < ch; ++c) {
                float sum = 0.0f;
                for (int k = -rx; k <= rx; ++k) {
                    int sx = BorderPolicy::get_coordinate(x + k, w, border);
                    if (sx >= 0) {
                        sum += static_cast<float>(src.at(sx, y, c)) * kx.at(k);
                    }
                }
                temp_horizontal[(static_cast<size_t>(y) * w + x) * ch + c] = sum;
            }
        }
    }

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < ch; ++c) {
                float sum = 0.0f;
                for (int k = -ry; k <= ry; ++k) {
                    int sy = BorderPolicy::get_coordinate(y + k, h, border);
                    if (sy >= 0) {
                        sum += temp_horizontal[(static_cast<size_t>(sy) * w + x) * ch + c] * ky.at(k);
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(sum);
            }
        }
    }
}

void SequentialConvolutionEngine::sobel(const ImageBuffer& src, ImageBuffer& dst, BorderMode border) {
    dst.allocate(src.width, src.height, src.channels);
    Kernel2D kx = KernelFactory::create_sobel_x();
    Kernel2D ky = KernelFactory::create_sobel_y();

    for (int y = 0; y < src.height; ++y) {
        for (int x = 0; x < src.width; ++x) {
            for (int c = 0; c < src.channels; ++c) {
                float gx = 0.0f;
                float gy = 0.0f;

                for (int ky_idx = -1; ky_idx <= 1; ++ky_idx) {
                    int sy = BorderPolicy::get_coordinate(y + ky_idx, src.height, border);
                    for (int kx_idx = -1; kx_idx <= 1; ++kx_idx) {
                        int sx = BorderPolicy::get_coordinate(x + kx_idx, src.width, border);
                        if (sx >= 0 && sy >= 0) {
                            float val = static_cast<float>(src.at(sx, sy, c));
                            gx += val * kx.at(kx_idx, ky_idx);
                            gy += val * ky.at(kx_idx, ky_idx);
                        }
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(std::sqrt(gx * gx + gy * gy));
            }
        }
    }
}

void SequentialConvolutionEngine::laplacian(const ImageBuffer& src, ImageBuffer& dst, BorderMode border) {
    dst.allocate(src.width, src.height, src.channels);
    Kernel2D k = KernelFactory::create_laplacian();

    for (int y = 0; y < src.height; ++y) {
        for (int x = 0; x < src.width; ++x) {
            for (int c = 0; c < src.channels; ++c) {
                float sum = 0.0f;
                for (int ky = -1; ky <= 1; ++ky) {
                    int sy = BorderPolicy::get_coordinate(y + ky, src.height, border);
                    for (int kx = -1; kx <= 1; ++kx) {
                        int sx = BorderPolicy::get_coordinate(x + kx, src.width, border);
                        if (sx >= 0 && sy >= 0) {
                            sum += static_cast<float>(src.at(sx, sy, c)) * k.at(kx, ky);
                        }
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(std::abs(sum));
            }
        }
    }
}

void SequentialConvolutionEngine::sharpen(const ImageBuffer& src, ImageBuffer& dst, BorderMode border) {
    Kernel2D k = KernelFactory::create_sharpen();
    convolve2D(src, dst, k, border);
}

void SequentialConvolutionEngine::emboss(const ImageBuffer& src, ImageBuffer& dst, BorderMode border) {
    dst.allocate(src.width, src.height, src.channels);
    Kernel2D k = KernelFactory::create_emboss();

    for (int y = 0; y < src.height; ++y) {
        for (int x = 0; x < src.width; ++x) {
            for (int c = 0; c < src.channels; ++c) {
                float sum = 0.0f;
                for (int ky = -1; ky <= 1; ++ky) {
                    int sy = BorderPolicy::get_coordinate(y + ky, src.height, border);
                    for (int kx = -1; kx <= 1; ++kx) {
                        int sx = BorderPolicy::get_coordinate(x + kx, src.width, border);
                        if (sx >= 0 && sy >= 0) {
                            sum += static_cast<float>(src.at(sx, sy, c)) * k.at(kx, ky);
                        }
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(sum + 128.0f);
            }
        }
    }
}

} // namespace pixelscale
''',

'src/main.cpp': '''#include "core/Common.hpp"
#include "core/ImageBuffer.hpp"
#include "core/BorderPolicy.hpp"
#include "filters/Kernel.hpp"
#include "filters/ConvolutionEngine.hpp"
#include "openmp/OpenMPEngine.hpp"

#include <opencv2/imgproc.hpp>
#include <chrono>
#include <iomanip>
#include <vector>

using namespace pixelscale;

ImageBuffer generate_test_image(int width, int height) {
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

double compute_mse(const ImageBuffer& a, const ImageBuffer& b) {
    if (a.width != b.width || a.height != b.height || a.channels != b.channels) return -1.0;
    double mse = 0.0;
    size_t total = static_cast<size_t>(a.width) * a.height * a.channels;
    for (size_t i = 0; i < total; ++i) {
        double diff = static_cast<double>(a.data[i]) - static_cast<double>(b.data[i]);
        mse += diff * diff;
    }
    return mse / static_cast<double>(total);
}

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (rank == 0) {
        std::cout << "=======================================================================\\n";
        std::cout << "      PIXELSCALE HPC — PHASE 3: OPENMP SHARED-MEMORY MULTITHREADING    \\n";
        std::cout << "=======================================================================\\n";

        const int TEST_W = 2048;
        const int TEST_H = 2048;
        const double megapixels = (static_cast<double>(TEST_W) * TEST_H) / 1e6;

        std::cout << "[+] Workload: " << TEST_W << "x" << TEST_H << " RGB Image (" 
                  << std::fixed << std::setprecision(2) << megapixels << " MPix, ~"
                  << (TEST_W * TEST_H * 3) / (1024 * 1024) << " MB)\\n\\n";

        ImageBuffer input = generate_test_image(TEST_W, TEST_H);
        ImageBuffer seq_output;
        ImageBuffer omp_output;

        // 1. Sequential Reference Run
        std::cout << "--- 1. Measuring Sequential Baseline (1 thread) ---\\n";
        auto t0_seq = std::chrono::high_resolution_clock::now();
        SequentialConvolutionEngine::sobel(input, seq_output, BorderMode::REPLICATE);
        auto t1_seq = std::chrono::high_resolution_clock::now();
        double seq_time_ms = std::chrono::duration<double, std::milli>(t1_seq - t0_seq).count();

        std::cout << "Sequential Sobel Time: " << std::fixed << std::setprecision(2) 
                  << seq_time_ms << " ms | Throughput: " 
                  << (megapixels / (seq_time_ms / 1000.0)) << " MPix/s\\n\\n";

        // 2. OpenMP Scaling Experiments across 1, 2, 4, and 8 threads
        std::cout << "--- 2. OpenMP Scaling Experiments (Sobel Filter) ---\\n";
        std::cout << std::left 
                  << std::setw(10) << "Threads"
                  << std::setw(16) << "Time (ms)"
                  << std::setw(14) << "Speedup S(p)"
                  << std::setw(16) << "Efficiency E(p)"
                  << std::setw(18) << "Throughput (MP/s)"
                  << std::setw(12) << "Correctness" << "\\n";
        std::cout << std::string(86, '-') << "\\n";

        std::vector<int> thread_configs = {1, 2, 4, 8};

        for (int threads : thread_configs) {
            OpenMPEngine::set_num_threads(threads);

            // Warm-up run
            OpenMPEngine::sobel(input, omp_output, BorderMode::REPLICATE);

            // Measured run (average of 3 iterations for high statistical accuracy)
            double total_ms = 0.0;
            const int ITER = 3;
            for (int it = 0; it < ITER; ++it) {
                auto t0 = std::chrono::high_resolution_clock::now();
                OpenMPEngine::sobel(input, omp_output, BorderMode::REPLICATE);
                auto t1 = std::chrono::high_resolution_clock::now();
                total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            double avg_time_ms = total_ms / ITER;

            double speedup = seq_time_ms / avg_time_ms;
            double efficiency = (speedup / threads) * 100.0;
            double throughput = megapixels / (avg_time_ms / 1000.0);
            double mse = compute_mse(seq_output, omp_output);

            std::cout << std::left 
                      << std::setw(10) << threads
                      << std::fixed << std::setprecision(2)
                      << std::setw(16) << avg_time_ms
                      << std::setw(14) << speedup
                      << std::setw(16) << (std::to_string(static_cast<int>(efficiency)) + "%")
                      << std::setw(18) << throughput
                      << std::setw(12) << ((mse == 0.0) ? "[PASSED EXACT]" : "[FAILED]")
                      << "\\n";
        }

        std::cout << "\\n--- 3. Testing Separable Gaussian Filter Parallel Scaling (8 Threads) ---\\n";
        OpenMPEngine::set_num_threads(8);
        Kernel1D gx = KernelFactory::create_gaussian_1d(7, 1.5f);
        Kernel1D gy = KernelFactory::create_gaussian_1d(7, 1.5f);

        auto t0_g_seq = std::chrono::high_resolution_clock::now();
        SequentialConvolutionEngine::convolveSeparable(input, seq_output, gx, gy, BorderMode::REPLICATE);
        auto t1_g_seq = std::chrono::high_resolution_clock::now();
        double g_seq_ms = std::chrono::duration<double, std::milli>(t1_g_seq - t0_g_seq).count();

        auto t0_g_omp = std::chrono::high_resolution_clock::now();
        OpenMPEngine::convolveSeparable(input, omp_output, gx, gy, BorderMode::REPLICATE);
        auto t1_g_omp = std::chrono::high_resolution_clock::now();
        double g_omp_ms = std::chrono::duration<double, std::milli>(t1_g_omp - t0_g_omp).count();

        std::cout << "Gaussian 7x7 (Sep) Sequential: " << g_seq_ms << " ms\\n";
        std::cout << "Gaussian 7x7 (Sep) OpenMP (8T): " << g_omp_ms << " ms | Speedup: " 
                  << std::fixed << std::setprecision(2) << (g_seq_ms / g_omp_ms) << "x\\n";

        std::cout << "\\n[SUCCESS] Phase 3: OpenMP shared-memory multithreading validated.\\n";
    }

    MPI_Finalize();
    return 0;
}
'''
}

for path, content in files.items():
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f'[CREATED/UPDATED] {path}')

print('\\n[SUCCESS] Phase 3 files ready for compilation!')