"""
PixelScale HPC — Live Grading Rubric Demonstration Script
Executes:
  1. Automated Correctness Proof (Sequential == OpenMP == MPI == Hybrid, MSE = 0.0)
  2. Large Workload Demo (4096x4096 Sequential vs Hybrid 2x4)
  3. Massive Image Stress Test (8192x8192 = 67.1 MPix, ~192 MB RGB)
"""
import subprocess
import shutil
import os
import sys

MPIEXEC = shutil.which("mpiexec") or r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
ENGINE = os.path.join("build", "bin", "pixelscale_engine.exe")
TESTS = os.path.join("build", "bin", "pixelscale_tests.exe")

def run_step(title, cmd):
    print("\n" + "=" * 75)
    print(f"  {title}")
    print("=" * 75)
    res = subprocess.run(cmd, text=True)
    if res.returncode != 0:
        print(f"[ERROR] Step failed with code {res.returncode}")
        sys.exit(res.returncode)

def main():
    run_step("1. VERIFYING CORRECTNESS (SEQUENTIAL == OPENMP == MPI == HYBRID, 4 RANKS)",
             [MPIEXEC, "-n", "4", TESTS])

    run_step("2. LARGE IMAGE SEQUENTIAL BASELINE (4096x4096 RGB = 16.78 MPix)",
             [MPIEXEC, "-n", "1", ENGINE, "--synth", "4096", "4096", "--filter", "sobel", "--mode", "sequential", "--benchmark", "--iterations", "2"])

    run_step("3. LARGE IMAGE HYBRID MPI+OPENMP (4096x4096, 2 MPI x 4 OMP, 2D TILES 256x256)",
             [MPIEXEC, "-n", "2", ENGINE, "--synth", "4096", "4096", "--filter", "sobel", "--mode", "hybrid", "--threads", "4", "--partition", "tile", "--tile-size", "256", "--benchmark", "--iterations", "2"])

    run_step("4. ULTRA-LARGE STRESS WORKLOAD (8192x8192 RGB = 67.11 MPix, ~192 MB RAW)",
             [MPIEXEC, "-n", "4", ENGINE, "--synth", "8192", "8192", "--filter", "sobel", "--mode", "hybrid", "--threads", "2", "--partition", "tile", "--tile-size", "256"])

    print("\n[DEMO COMPLETE] All rubric criteria demonstrated live!")

if __name__ == "__main__":
    main()