#include "core/Common.hpp"
#include "core/ImageBuffer.hpp"
#include "core/BorderPolicy.hpp"
#include "filters/Kernel.hpp"
#include "filters/ConvolutionEngine.hpp"
#include "openmp/OpenMPEngine.hpp"
#include "mpi/MPIEngine.hpp"
#include "mpi/AdvancedMPIEngine.hpp"
#include "partitioning/RowPartitioner.hpp"
#include "partitioning/TilePartitioner.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace pixelscale;

static int tests_passed = 0;
static int tests_failed = 0;

#define ASSERT_TRUE(cond, msg) \
    do { \
        if (!(cond)) { \
            if (rank == 0) std::cerr << "[FAIL] " << msg << " (Line " << __LINE__ << ")\n"; \
            tests_failed++; \
        } else { \
            tests_passed++; \
        } \
    } while(0)

static double calc_mse(const ImageBuffer& a, const ImageBuffer& b) {
    if (a.width != b.width || a.height != b.height || a.channels != b.channels) return 999999.0;
    double mse = 0.0;
    for (size_t i = 0; i < a.data.size(); ++i) {
        double d = static_cast<double>(a.data[i]) - static_cast<double>(b.data[i]);
        mse += d * d;
    }
    return mse / static_cast<double>(a.data.size());
}

static ImageBuffer make_pattern(int w, int h) {
    ImageBuffer img(w, h, 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            img.at(x, y, 0) = static_cast<uint8_t>((x * 7 + y * 3) % 256);
            img.at(x, y, 1) = static_cast<uint8_t>((x * 11 + y * 5) % 256);
            img.at(x, y, 2) = static_cast<uint8_t>((x * 13 + y * 17) % 256);
        }
    }
    return img;
}

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if (rank == 0) {
        std::cout << "===============================================================\n";
        std::cout << "   PIXELSCALE HPC — PHASE 10: AUTOMATED C++ & MPI TEST SUITE   \n";
        std::cout << "===============================================================\n";
        std::cout << "[+] Running across " << world_size << " MPI rank(s)...\n\n";
    }

    if (rank == 0) {
        Kernel2D box = KernelFactory::create_box_blur(5);
        float box_sum = std::accumulate(box.weights.begin(), box.weights.end(), 0.0f);
        ASSERT_TRUE(std::abs(box_sum - 1.0f) < 1e-5f, "Box Blur 5x5 weights sum to 1.0");

        Kernel1D g1 = KernelFactory::create_gaussian_1d(7, 1.5f);
        float g_sum = std::accumulate(g1.weights.begin(), g1.weights.end(), 0.0f);
        ASSERT_TRUE(std::abs(g_sum - 1.0f) < 1e-5f, "Gaussian 1D 7-tap weights sum to 1.0");

        bool threw = false;
        try { KernelFactory::create_box_blur(4); } catch (const std::invalid_argument&) { threw = true; }
        ASSERT_TRUE(threw, "Even kernel size rejects with std::invalid_argument");

        ASSERT_TRUE(BorderPolicy::get_coordinate(-2, 10, BorderMode::REPLICATE) == 0, "Border Replicate low");
        ASSERT_TRUE(BorderPolicy::get_coordinate(12, 10, BorderMode::REPLICATE) == 9, "Border Replicate high");
        ASSERT_TRUE(BorderPolicy::get_coordinate(-1, 10, BorderMode::REFLECT) == 0, "Border Reflect low");
        ASSERT_TRUE(BorderPolicy::get_coordinate(-1, 1, BorderMode::REFLECT) == 0, "Border Reflect 1x1 edge");
        ASSERT_TRUE(BorderPolicy::get_coordinate(-1, 10, BorderMode::CONSTANT) == -1, "Border Constant flag");

        ImageBuffer tiny = make_pattern(2, 2);
        ImageBuffer tiny_out;
        Kernel1D gx = KernelFactory::create_gaussian_1d(5, 1.0f);
        SequentialConvolutionEngine::convolveSeparable(tiny, tiny_out, gx, gx, BorderMode::REFLECT);
        ASSERT_TRUE(tiny_out.width == 2 && tiny_out.height == 2, "2x2 tiny image with 5x5 kernel succeeds");

        auto rparts = RowPartitioner::compute(1003, 500, 3, 4);
        int sum_rows = 0;
        for (const auto& p : rparts) sum_rows += p.num_rows;
        ASSERT_TRUE(sum_rows == 1003 && rparts[0].num_rows == 251 && rparts[3].num_rows == 250, "RowPartitioner uneven sum == 1003");

        auto tiles = TilePartitioner::generate_subtiles(500, 333, 256, 256);
        ASSERT_TRUE(tiles.size() == 4, "TilePartitioner 500x333 into 256x256 produces 4 tiles");

        bool load_threw = false;
        try { ImageBuffer::load("non_existent_file_xyz.png"); } catch (const std::runtime_error&) { load_threw = true; }
        ASSERT_TRUE(load_threw, "Invalid image path throws std::runtime_error");

        ImageBuffer uneven = make_pattern(333, 257);
        ImageBuffer seq_res, omp_res;
        OpenMPEngine::set_num_threads(4);

        SequentialConvolutionEngine::sobel(uneven, seq_res, BorderMode::REPLICATE);
        OpenMPEngine::sobel(uneven, omp_res, BorderMode::REPLICATE);
        ASSERT_TRUE(calc_mse(seq_res, omp_res) == 0.0, "OpenMP Sobel matches Sequential (MSE == 0.0)");

        SequentialConvolutionEngine::laplacian(uneven, seq_res, BorderMode::REFLECT);
        OpenMPEngine::laplacian(uneven, omp_res, BorderMode::REFLECT);
        ASSERT_TRUE(calc_mse(seq_res, omp_res) == 0.0, "OpenMP Laplacian matches Sequential (MSE == 0.0)");

        SequentialConvolutionEngine::sharpen(uneven, seq_res, BorderMode::CONSTANT);
        OpenMPEngine::sharpen(uneven, omp_res, BorderMode::CONSTANT);
        ASSERT_TRUE(calc_mse(seq_res, omp_res) == 0.0, "OpenMP Sharpen matches Sequential (MSE == 0.0)");

        SequentialConvolutionEngine::emboss(uneven, seq_res, BorderMode::REPLICATE);
        OpenMPEngine::emboss(uneven, omp_res, BorderMode::REPLICATE);
        ASSERT_TRUE(calc_mse(seq_res, omp_res) == 0.0, "OpenMP Emboss matches Sequential (MSE == 0.0)");
    }

    {
        ImageBuffer dist_in, seq_sobel, seq_gauss, par_out;
        const int W = 337, H = 263;

        if (rank == 0) {
            dist_in = make_pattern(W, H);
            SequentialConvolutionEngine::sobel(dist_in, seq_sobel, BorderMode::REPLICATE);
            Kernel1D gx = KernelFactory::create_gaussian_1d(7, 1.5f);
            SequentialConvolutionEngine::convolveSeparable(dist_in, seq_gauss, gx, gx, BorderMode::REPLICATE);
        }

        AdvancedMPIEngine::sobel_row_comm_mode(dist_in, par_out, BorderMode::REPLICATE, 2, CommStrategy::BLOCKING);
        if (rank == 0) ASSERT_TRUE(calc_mse(seq_sobel, par_out) == 0.0, "MPI 1D Row Blocking matches Sequential (Prime dims)");

        AdvancedMPIEngine::sobel_row_comm_mode(dist_in, par_out, BorderMode::REPLICATE, 2, CommStrategy::OVERLAPPED);
        if (rank == 0) ASSERT_TRUE(calc_mse(seq_sobel, par_out) == 0.0, "MPI 1D Row Overlapped matches Sequential (Prime dims)");

        AdvancedMPIEngine::sobel_2d_cartesian(dist_in, par_out, BorderMode::REPLICATE, 2, 128, OmpSchedulePolicy::DYNAMIC);
        if (rank == 0) ASSERT_TRUE(calc_mse(seq_sobel, par_out) == 0.0, "Hybrid 2D Cartesian matches Sequential (Prime dims)");

        MPIEngine::gaussian_separable(dist_in, par_out, 7, 1.5f, BorderMode::REPLICATE, 2);
        if (rank == 0) ASSERT_TRUE(calc_mse(seq_gauss, par_out) == 0.0, "Hybrid Gaussian 7x7 (Halo=3) matches Sequential");
    }

    if (rank == 0) {
        std::cout << "\n---------------------------------------------------------------\n";
        std::cout << "Tests Passed: " << tests_passed << " | Tests Failed: " << tests_failed << "\n";
        std::cout << "===============================================================\n";
    }

    MPI_Finalize();
    return (tests_failed == 0) ? 0 : 1;
}
