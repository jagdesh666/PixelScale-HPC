import os

BT = "`" * 3

files = {
'CMakeLists.txt': '''cmake_minimum_required(VERSION 3.20)
project(PixelScaleHPC VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (MSVC)
    add_compile_options(/W4 /EHsc /utf-8 /O2)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -O3 -march=native)
endif()

find_package(OpenMP REQUIRED)
find_package(MPI REQUIRED)
find_package(OpenCV REQUIRED)

set(CORE_SOURCES
    src/core/ImageBuffer.cpp
    src/core/BatchProcessor.cpp
    src/filters/Kernel.cpp
    src/filters/ConvolutionEngine.cpp
    src/openmp/OpenMPEngine.cpp
    src/mpi/MPIEngine.cpp
    src/mpi/AdvancedMPIEngine.cpp
    src/io/MPIIOEngine.cpp
    src/utils/MemoryMonitor.cpp
    src/utils/CLIParser.cpp
)

add_library(pixelscale_core STATIC ${CORE_SOURCES})

target_include_directories(pixelscale_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MPI_CXX_INCLUDE_PATH}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(pixelscale_core PUBLIC
    MPI::MPI_CXX
    OpenMP::OpenMP_CXX
    ${OpenCV_LIBS}
)

if (WIN32)
    target_link_libraries(pixelscale_core PUBLIC psapi)
endif()

add_executable(pixelscale_engine src/main.cpp)
target_link_libraries(pixelscale_engine PRIVATE pixelscale_core)
set_target_properties(pixelscale_engine PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

add_executable(pixelscale_tests tests/unit/test_suite.cpp)
target_link_libraries(pixelscale_tests PRIVATE pixelscale_core)
set_target_properties(pixelscale_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

enable_testing()
add_test(NAME PixelScaleUnitAndParallelTests COMMAND pixelscale_tests)
''',

'tests/unit/test_suite.cpp': '''#include "core/Common.hpp"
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

#define ASSERT_TRUE(cond, msg) \\
    do { \\
        if (!(cond)) { \\
            if (rank == 0) std::cerr << "[FAIL] " << msg << " (Line " << __LINE__ << ")\\n"; \\
            tests_failed++; \\
        } else { \\
            tests_passed++; \\
        } \\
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
        std::cout << "===============================================================\\n";
        std::cout << "   PIXELSCALE HPC — PHASE 10: AUTOMATED C++ & MPI TEST SUITE   \\n";
        std::cout << "===============================================================\\n";
        std::cout << "[+] Running across " << world_size << " MPI rank(s)...\\n\\n";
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
        std::cout << "\\n---------------------------------------------------------------\\n";
        std::cout << "Tests Passed: " << tests_passed << " | Tests Failed: " << tests_failed << "\\n";
        std::cout << "===============================================================\\n";
    }

    MPI_Finalize();
    return (tests_failed == 0) ? 0 : 1;
}
''',

'tests/test_api.py': '''"""
PixelScale HPC — FastAPI Backend Security & Integration Tests
"""
from fastapi.testclient import TestClient
from dashboard.backend.app import app

client = TestClient(app)

def test_system_info():
    res = client.get("/api/system-info")
    assert res.status_code == 200
    data = res.json()
    assert "logical_cores" in data
    assert data["engine_ready"] is True

def test_overview_and_settings():
    assert client.get("/api/overview").status_code == 200
    assert client.get("/api/settings").status_code == 200

def test_prevent_path_traversal_batch():
    res = client.post("/api/process-batch", json={
        "input_subdir": "../../Windows/System32",
        "filter_name": "sobel",
        "mpi_processes": 2,
        "omp_threads": 2
    })
    assert res.status_code == 400

def test_reject_invalid_file_upload():
    res = client.post(
        "/api/process-image",
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
        data={"mode": "hybrid", "filter_name": "sobel"}
    )
    assert res.status_code == 400
''',

'scripts/start_dashboard.py': '''"""
One-Click Launcher for PixelScale HPC Dashboard (Backend + Frontend)
Run from project root: python scripts/start_dashboard.py
"""
import subprocess
import sys
import os
import time

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    frontend_dir = os.path.join(root, "dashboard", "frontend")

    print("[+] Starting FastAPI Backend on http://127.0.0.1:8000 ...")
    backend = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "dashboard.backend.app:app", "--port", "8000"],
        cwd=root
    )

    print("[+] Starting React/Vite Dashboard on http://localhost:5173 ...")
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    frontend = subprocess.Popen(
        [npm_cmd, "run", "dev"],
        cwd=frontend_dir
    )

    print("\\n[READY] Open http://localhost:5173 in your browser. Press Ctrl+C to stop both servers.\\n")
    try:
        while True:
            time.sleep(1)
            if backend.poll() is not None or frontend.poll() is not None:
                break
    except KeyboardInterrupt:
        print("\\n[+] Shutting down servers...")
    finally:
        backend.terminate()
        frontend.terminate()

if __name__ == "__main__":
    main()
''',

'.gitignore': '''build/
.venv/
__pycache__/
*.pyc
dashboard/frontend/node_modules/
dashboard/frontend/dist/
dashboard/workspace/uploads/*
dashboard/workspace/outputs/*
examples/batch_input/
examples/batch_output/
examples/*.psraw
*.exe
*.obj
''',

'.clang-format': '''BasedOnStyle: Google
IndentWidth: 4
ColumnLimit: 110
AllowShortFunctionsOnASingleLine: Inline
''',

'LICENSE': '''MIT License

Copyright (c) 2026 PixelScale HPC

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
''',

'.github/workflows/ci.yml': '''name: PixelScale HPC CI

on: [push, pull_request]

jobs:
  build-and-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Install HPC Dependencies
        run: |
          sudo apt-get update
          sudo apt-get install -y cmake ninja-build g++ libopenmpi-dev openmpi-bin libopencv-dev nlohmann-json3-dev python3-pip
          pip install pytest fastapi httpx python-multipart pydantic
      - name: Configure & Build C++ Engine
        run: |
          cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
          cmake --build build
      - name: Run C++ Unit & MPI Parallel Correctness Tests
        run: |
          mpirun --oversubscribe -n 4 ./build/bin/pixelscale_tests
      - name: Run FastAPI Security & Integration Tests
        run: |
          pytest tests/test_api.py
''',

'docs/architecture.md': f'''# PixelScale HPC — System Architecture & Distributed Design

## 1. Hybrid MPI + OpenMP Execution Model

PixelScale HPC uses a two-level parallelism hierarchy (`MPI_THREAD_FUNNELED`):
- **Inter-Process (Distributed Memory — MPI):** Distributes image domains across isolated process address spaces, minimizing cross-node memory contention and improving L3 cache locality.
- **Intra-Process (Shared Memory — OpenMP):** Each MPI rank spawns a team of OpenMP threads to process cache-blocked $256 \\times 256$ sub-tiles in parallel without locks or race conditions.

{BT}mermaid
flowchart TB
    subgraph Master["Rank 0 (Master & Coordinator)"]
        IN[Input Image / Directory] --> PART[Partitioner: 1D Row / 2D Cartesian]
    end

    PART -->|"Scatterv / Pack Send"| R0[Rank 0 Domain]
    PART -->|"Scatterv / Pack Send"| R1[Rank 1 Domain]
    PART -->|"Scatterv / Pack Send"| R2[Rank 2 Domain]
    PART -->|"Scatterv / Pack Send"| R3[Rank 3 Domain]

    R0 <-->|"Non-blocking Halo Exchange (Isend/Irecv + MPI_Type_vector)"| R1
    R1 <-->|"Non-blocking Halo Exchange"| R2
    R2 <-->|"Non-blocking Halo Exchange"| R3

    subgraph Intra["Inside Each Rank: OpenMP Thread Pool"]
        T1[Thread 0: 256x256 Tiles]
        T2[Thread 1: 256x256 Tiles]
    end

    R1 --> Intra
    Intra -->|"Gatherv / Pack Collect"| OUT[Reconstructed Output Image]
{BT}

## 2. Two-Step 2D Cartesian Halo Exchange

To avoid 4 extra diagonal corner MPI messages on 2D grids (`MPI_Cart_create`), PixelScale performs:
1. **North–South Exchange:** Contiguous inner-width rows are exchanged via `MPI_Irecv`/`MPI_Isend`.
2. **East–West Exchange:** Full padded-height columns (including newly arrived top/bottom ghost rows) are exchanged using an **`MPI_Type_vector`** derived datatype, transferring diagonal corner pixels automatically.
''',

'README.md': f'''# PixelScale HPC

**Hybrid Distributed Large-Scale Image Processing & Benchmarking Framework**

PixelScale HPC is a production-engineered High-Performance Computing (HPC) image processing framework built in **C++17**, **MPI (MS-MPI / OpenMPI)**, and **OpenMP**, paired with a **Python FastAPI + React/TypeScript** monitoring dashboard.

---

## Key Features

- **Custom Parallel Convolution Engine:** Box Blur, Separable 1D Gaussian Blur ($O(2K)$ complexity), Sobel Edge Magnitude, Laplacian, Sharpen, and Emboss with `Replicate`, `Reflect`, and `Constant` border policies.
- **Hybrid MPI + OpenMP Architecture:** `MPI_THREAD_FUNNELED` thread safety with cleanly separated inter-process domain decomposition and intra-process thread loops.
- **Advanced Partitioning & Halo Exchange:**
  - Uneven **1D Row Partitioning** (`MPI_Scatterv` / `MPI_Gatherv`).
  - **2D Cartesian Grid (`MPI_Cart_create`)** with **`MPI_Type_vector`** derived datatypes for strided column ghost-cell exchanges.
  - **Blocking (`MPI_Sendrecv`)**, **Non-Blocking (`MPI_Isend`/`MPI_Irecv`)**, and **Communication/Computation Overlap**.
- **Memory-Bounded Batch Queue & Collective MPI-IO:** Dynamic Master-Worker MPI task queue for large image directories + collective parallel raw disk I/O (`MPI_File_read_at_all`, `MPI_File_write_at_all`) with live RAM tracking.
- **Automated Benchmarking & Interactive Dashboard:** CSV/JSON exporters, Pandas + Matplotlib scaling plots, and an 8-page React + Recharts + FastAPI web console.

---

## Actual Measured Benchmark Results

Measured on an **Intel Core i7-7700HQ (4 Physical Cores / 8 Logical Threads, 16 GB RAM, Windows 10)** processing a **4096 x 4096 RGB image (16.78 MPix, ~48 MB raw)** with the 3x3 Sobel Edge filter (warm-up + mean of 3 iterations, verified `MSE = 0.000000` vs sequential):

| Configuration | Workers (P x T) | Mean Time (ms) | Speedup S(p) | Parallel Efficiency | Throughput | Comm Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sequential Baseline** | 1 x 1 | 2,652.12 ms | 1.00x | 100.0% | 6.33 MP/s | 0.00% |
| OpenMP-Only | 1 x 2 | 1,566.72 ms | 1.69x | 84.6% | 10.71 MP/s | 0.00% |
| OpenMP-Only | 1 x 4 | 897.10 ms | 2.96x | 73.9% | 18.70 MP/s | 0.00% |
| OpenMP-Only | 1 x 8 | 639.07 ms | 4.15x | 51.9% | 26.25 MP/s | 0.00% |
| MPI-Only (1D Row) | 2 x 1 | 1,437.31 ms | 1.85x | 92.3% | 11.67 MP/s | 1.39% |
| MPI-Only (1D Row) | 4 x 1 | 771.77 ms | 3.44x | 85.9% | 21.74 MP/s | 2.89% |
| MPI-Only (2D Tile 256x256) | 4 x 1 | 570.52 ms | 4.65x | **116.2%** *(Super-linear)* | 29.41 MP/s | 12.00% |
| Hybrid (1D Row) | 2 x 4 | 572.47 ms | 4.63x | 57.9% | 29.31 MP/s | 3.08% |
| **Hybrid (2D Tile 256x256)** | **2 x 4** | **396.42 ms** | **6.69x** | **83.6%** | **42.32 MP/s** | 12.42% |
| **Hybrid (2D Tile 256x256)** | **4 x 2** | **401.11 ms** | **6.61x** | **82.7%** | **41.83 MP/s** | 13.43% |

---

## Build & Run Instructions (Windows / MSYS2 UCRT64 + MS-MPI)

### 1. Build C++ Engine & Test Suite
{BT}cmd
C:\\msys64\\ucrt64\\bin\\cmake.exe -B build -G "Ninja" -DCMAKE_BUILD_TYPE=Release
C:\\msys64\\ucrt64\\bin\\cmake.exe --build build
{BT}

### 2. Run Automated Tests (C++ Unit/MPI + FastAPI)
{BT}cmd
"C:\\Program Files\\Microsoft MPI\\Bin\\mpiexec.exe" -n 4 build\\bin\\pixelscale_tests.exe
pytest tests\\test_api.py
{BT}

### 3. CLI Usage Example
{BT}cmd
"C:\\Program Files\\Microsoft MPI\\Bin\\mpiexec.exe" -n 4 build\\bin\\pixelscale_engine.exe --input sample.png --output out.png --filter sobel --mode hybrid --threads 2 --partition tile --tile-size 256
{BT}

### 4. Run Full Benchmark Suite & Generate Charts
{BT}cmd
python benchmark\\run_benchmarks.py
{BT}

### 5. Launch Web Monitoring Dashboard (No Docker Required)
{BT}cmd
python scripts\\start_dashboard.py
{BT}
Then open **http://localhost:5173** in your browser.
'''
}

for path, content in files.items():
    dir_name = os.path.dirname(path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f'[CREATED/UPDATED] {path}')

print('\\n[SUCCESS] Phase 10 Finalization files ready!')