# PixelScale HPC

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
```cmd
C:\msys64\ucrt64\bin\cmake.exe -B build -G "Ninja" -DCMAKE_BUILD_TYPE=Release
C:\msys64\ucrt64\bin\cmake.exe --build build
```

### 2. Run Automated Tests (C++ Unit/MPI + FastAPI)
```cmd
"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -n 4 build\bin\pixelscale_tests.exe
pytest tests\test_api.py
```

### 3. CLI Usage Example
```cmd
"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -n 4 build\bin\pixelscale_engine.exe --input sample.png --output out.png --filter sobel --mode hybrid --threads 2 --partition tile --tile-size 256
```

### 4. Run Full Benchmark Suite & Generate Charts
```cmd
python benchmark\run_benchmarks.py
```

### 5. Launch Web Monitoring Dashboard (No Docker Required)
```cmd
python scripts\start_dashboard.py
```
Then open **http://localhost:5173** in your browser.
