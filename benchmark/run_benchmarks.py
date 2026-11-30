"""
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
MPIEXEC = shutil.which("mpiexec") or r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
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
    print(f"OS: {hw['os']} | Logical Cores: {hw['logical_cores']} | RAM: {hw['ram_gb']} GB\n")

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

    print(f"\n[+] Exported CSV:  {csv_path}")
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
        mf.write("# PixelScale HPC — Automated Benchmark Report\n\n")
        mf.write("## Hardware & Environment\n")
        mf.write(f"- **OS:** {hw['os']}\n")
        mf.write(f"- **Processor:** {hw['processor']}\n")
        mf.write(f"- **Logical Cores:** {hw['logical_cores']}\n")
        mf.write(f"- **System RAM:** {hw['ram_gb']} GB\n\n")
        mf.write("## Strong Scaling Summary (4096 x 4096 Sobel Filter)\n\n")
        cols = ["experiment_label", "mpi_processes", "omp_threads", "mean_ms", "speedup", "efficiency_pct", "throughput_mp_sec", "comm_overhead_pct"]
        mf.write(strong_df[cols].to_markdown(index=False) + "\n\n")
        mf.write("## Generated Visualizations\n")
        for img_file in sorted(os.listdir(CHARTS_DIR)):
            mf.write(f"### {img_file}\n![{img_file}](charts/{img_file})\n\n")

    print(f"[+] Generated 6 Charts in: {CHARTS_DIR}")
    print(f"[+] Generated Report at:   {md_path}")
    print("\n[SUCCESS] Phase 8 Benchmarking & Analytics complete!")

if __name__ == "__main__":
    main()
