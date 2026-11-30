# PixelScale HPC — System Architecture & Distributed Design

## 1. Hybrid MPI + OpenMP Execution Model

PixelScale HPC uses a two-level parallelism hierarchy (`MPI_THREAD_FUNNELED`):
- **Inter-Process (Distributed Memory — MPI):** Distributes image domains across isolated process address spaces, minimizing cross-node memory contention and improving L3 cache locality.
- **Intra-Process (Shared Memory — OpenMP):** Each MPI rank spawns a team of OpenMP threads to process cache-blocked $256 \times 256$ sub-tiles in parallel without locks or race conditions.

```mermaid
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
```

## 2. Two-Step 2D Cartesian Halo Exchange

To avoid 4 extra diagonal corner MPI messages on 2D grids (`MPI_Cart_create`), PixelScale performs:
1. **North–South Exchange:** Contiguous inner-width rows are exchanged via `MPI_Irecv`/`MPI_Isend`.
2. **East–West Exchange:** Full padded-height columns (including newly arrived top/bottom ghost rows) are exchanged using an **`MPI_Type_vector`** derived datatype, transferring diagonal corner pixels automatically.
