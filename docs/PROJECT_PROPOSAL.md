# Project Proposal — Parallel and Distributed Computing (PDC)

**Project Title:** PixelScale HPC — Hybrid Distributed Large-Scale Image Processing & Benchmarking Framework  
**Parallel Model:** Hybrid Distributed + Shared-Memory (**MPI + OpenMP**)  
**Target Problem Size:** Large-scale high-resolution images (**4096×4096** up to **8192×8192+** pixels, 50–200 MB raw RGB) and heterogeneous batch image directories  

---

### Group Members (Max 3)
1. **[Jagdesh]** — Roll No: `[23k-0543]`
2. **[Moksh]** — Roll No: `[23k-0873]`
3. **[Ahsan Raza]** — Roll No: `[23k-0884]`

---

### 1. Problem Statement & Motivation
Modern computer vision pipelines routinely process ultra-high-resolution satellite, medical, and industrial images (16–400 Megapixels) and large batch directories. Applying 2D spatial convolution kernels (Sobel edge detection, Gaussian blur, Laplacian sharpening) sequentially on a single CPU core scales quadratically with image resolution and kernel size, leading to severe latency bottlenecks.

### 2. Proposed Parallel Architecture (Hybrid MPI + OpenMP)
To maximize performance across multi-core and distributed environments, we propose a two-level **Hybrid MPI + OpenMP** C++17 engine (`MPI_THREAD_FUNNELED`):
* **Inter-Process Level (MPI):** Decomposes images across isolated process memory spaces using both **1D Row Partitioning** (`MPI_Scatterv`/`MPI_Gatherv`) and **2D Cartesian Tile Partitioning** (`MPI_Cart_create` + `MPI_Type_vector`). Adjacent ranks exchange boundary ghost pixels (halos) using non-blocking `MPI_Irecv`/`MPI_Isend` overlapped with interior pixel computation.
* **Intra-Process Level (OpenMP):** Each MPI process deploys a shared-memory thread team (`#pragma omp parallel for`) across cache-blocked 2D sub-tiles (128×128 to 1024×1024) with configurable scheduling (`static`, `dynamic`, `guided`).
* **Parallel I/O & Batching:** Collective raw file access (`MPI_File_read_at_all`, `MPI_File_write_at_all`) and a Dynamic Master-Worker MPI queue for directory batches.

### 3. Implementation & Evaluation Plan
1. **Sequential Reference:** Hand-written C++17 convolution kernels verified against OpenCV (`MSE = 0.0`).
2. **OpenMP & MPI Engines:** Independent shared-memory and distributed-memory engines supporting uneven image dimensions.
3. **Hybrid Integration & Optimization:** 2D Cartesian tiling, communication/computation overlap, and L2 cache optimization.
4. **Benchmarking & Reporting:** Strong scaling, weak scaling, speedup, parallel efficiency, and communication overhead measurements across 1–8 workers, plus a FastAPI + React monitoring dashboard.
