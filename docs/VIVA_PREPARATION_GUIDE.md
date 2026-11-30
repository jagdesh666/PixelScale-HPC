# PixelScale HPC — Viva & Oral Defense Preparation Guide (3 Marks)

Use this cheat sheet to answer every technical question from your instructor confidently and point directly to the code in PyCharm.

---

### Quick Code Walkthrough Map (If asked "Show me your code")
1. **Sequential Baseline:** `src/filters/ConvolutionEngine.cpp` (`convolve2D`, `convolveSeparable`, `sobel`)
2. **OpenMP Parallelism:** `src/openmp/OpenMPEngine.cpp` (`#pragma omp parallel for schedule(static)`)
3. **Uneven Row Decomposition:** `include/partitioning/RowPartitioner.hpp` (`base_rows + (r < remainder ? 1 : 0)`)
4. **MPI + Non-Blocking Halo + Overlap:** `src/mpi/AdvancedMPIEngine.cpp` (`sobel_row_comm_mode`)
5. **2D Cartesian + Derived Datatype:** `src/mpi/AdvancedMPIEngine.cpp` (`MPI_Cart_create`, `MPI_Type_vector`)
6. **Dynamic Batch Queue:** `src/core/BatchProcessor.cpp` (`MPI_ANY_SOURCE` master-worker loop)
7. **Collective MPI-IO:** `src/io/MPIIOEngine.cpp` (`MPI_File_read_at_all`, `MPI_File_write_at_all`)

---

### Top 10 Viva Questions & Crisp Answers

**Q1. What parallelization model did you use and why `MPI_THREAD_FUNNELED`?**  
> We implemented a **Hybrid MPI + OpenMP** model. `MPI_THREAD_FUNNELED` guarantees that only the main thread of each MPI process makes MPI calls (`MPI_Scatterv`, `MPI_Irecv`, `MPI_Isend`), while worker OpenMP threads execute pure CPU loops in parallel. It avoids the lock-contention overhead of `MPI_THREAD_MULTIPLE`.

**Q2. What is the "Halo / Ghost Cell" problem in distributed image convolution, and how did you solve it?**  
> When an image is split across MPI ranks, a $3 \times 3$ or $7 \times 7$ kernel at the top/bottom row of Rank $r$ needs neighboring pixels owned by Rank $r-1$ and $r+1$. Each rank allocates `local_rows + 2 * halo` rows and exchanges boundary rows with neighbors using non-blocking `MPI_Irecv` + `MPI_Isend` + `MPI_Waitall`. Physical image edges (top of Rank 0, bottom of last rank) apply `BorderPolicy` (Replicate/Reflect/Constant).

**Q3. Why did you use `MPI_Irecv` / `MPI_Isend` instead of `MPI_Send` / `MPI_Recv`?**  
> Standard blocking `MPI_Send` between neighboring ranks can deadlock if every rank tries to send before receiving. Non-blocking `MPI_Irecv` + `MPI_Isend` is deadlock-free and allowed us to implement **Communication/Computation Overlap**: computing interior rows (`halo .. local_rows - halo`) *while* halo transfers run in the background, reducing exposed halo wait time to `0.01 ms`.

**Q4. How do you handle images whose height is not divisible by the number of MPI processes?**  
> In `RowPartitioner::compute`, we compute `base = H / P` and `rem = H % P`. The first `rem` ranks get `base + 1` rows and the rest get `base` rows. Because ranks receive different byte sizes, we use **`MPI_Scatterv`** and **`MPI_Gatherv`** with per-rank `sendcounts` and `displs` arrays instead of `MPI_Scatter`. Our test suite validates this on prime dimensions like `337 × 263` and `2049 × 2051` with `MSE = 0.000000`.

**Q5. How does your 2D Cartesian decomposition work, and why did you use `MPI_Type_vector`?**  
> Using `MPI_Dims_create` and `MPI_Cart_create`, we arrange MPI ranks in a 2D grid (e.g., $2 \times 2$) and find neighbors via `MPI_Cart_shift`. While horizontal boundary rows are contiguous in memory, vertical left/right boundary columns are **non-contiguous** (strided by `padded_width * channels`). `MPI_Type_vector` defines this strided column layout so MPI transfers an entire column halo in one call. By doing North–South exchange before East–West exchange, all 4 diagonal corner ghost pixels are transferred automatically.

**Q6. Why did `MPI-Only 2D Tile (4×1)` get 116.2% efficiency (super-linear speedup), and why did `Hybrid 2×4` beat `OpenMP 1×8` (396 ms vs 639 ms)?**  
> Two reasons:
> 1. **L2 Cache Locality:** On a `4096 × 4096` RGB image (~48 MB), sequential execution thrashes CPU caches. Splitting into $256 \times 256$ tiles (`192 KB` per tile) fits the working set inside each core's **256 KB L2 cache**, producing super-linear speedup.
> 2. **Memory Isolation + Reduced Barriers:** Hybrid `2×4` and `4×2` split the memory footprint across isolated MPI processes while using fewer OpenMP threads per team, reducing thread synchronization barrier overhead compared to 8 OpenMP threads contending on a single buffer.

**Q7. Why did OpenMP parallel efficiency drop from 73.9% at 4 threads to 51.9% at 8 threads?**  
> Our CPU (Intel Core i7-7700HQ) has **4 physical cores** and **8 logical Hyper-Threads**. Threads 1–4 run on separate physical execution units, whereas threads 5–8 share the same 4 physical FPU/ALU pipelines and memory bus, causing contention.

**Q8. How did you optimize Gaussian Blur mathematically?**  
> Standard 2D convolution costs $O(K^2)$ per pixel ($7 \times 7 = 49$ ops). Because Gaussian kernels are separable, we split it into a horizontal 1D pass followed by a vertical 1D pass ($O(2K) = 14$ ops). Under MPI, each rank runs the horizontal pass on `local_rows + 2 * halo` rows so the vertical pass already has all neighbor data without needing a second MPI halo exchange.

**Q9. How do you ensure parallel output is 100% mathematically correct?**  
> We built an automated C++ & MPI test suite (`tests/unit/test_suite.cpp`) that runs Sequential, OpenMP, MPI Row, and Hybrid 2D Cartesian on identical inputs and asserts `MSE == 0.0` (exact pixel-for-pixel equality). All 20 tests pass.

**Q10. Why did you create `.psraw` for `MPI-IO` instead of reading PNG files directly with `MPI_File_read_at_all`?**  
> PNG/JPEG files use variable-length compressed bitstreams (DEFLATE/Huffman), so pixel row $y$ does not sit at a predictable byte offset. Our `.psraw` format has a 16-byte header followed by uncompressed contiguous pixels, allowing every MPI rank to seek directly to `16 + byte_offset` and read/write concurrently using `MPI_File_read_at_all` and `MPI_File_write_at_all`.
