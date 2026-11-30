"""
Phase 1 Verification: Test script executing the compiled C++ engine across MPI processes.
"""
import subprocess
import shutil
import sys
import os

def test_mpi_execution():
    mpiexec = shutil.which("mpiexec")
    if not mpiexec:
        # Check standard MS-MPI location on Windows
        msmpi_path = r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
        if os.path.exists(msmpi_path):
            mpiexec = msmpi_path
        else:
            print("[ERROR] 'mpiexec' was not found on PATH or default MS-MPI path.")
            return False

    binary_path = os.path.join("build", "bin", "pixelscale_engine.exe")
    if not os.path.exists(binary_path):
        binary_path = os.path.join("build", "bin", "Release", "pixelscale_engine.exe")
    if not os.path.exists(binary_path):
        binary_path = os.path.join("build", "bin", "Debug", "pixelscale_engine.exe")

    if not os.path.exists(binary_path):
        print(f"[ERROR] Compiled binary not found at: {binary_path}")
        print("Please build the C++ project first using CMake.")
        return False

    print(f"[+] Found mpiexec at: {mpiexec}")
    print(f"[+] Found engine at:  {binary_path}")
    print("\n[+] Launching 4 MPI processes with OpenMP enabled...\n")

    cmd = [mpiexec, "-n", "4", binary_path]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"  # 4 MPI ranks x 2 threads = 8 workers (matching your i7-7700HQ)

    result = subprocess.run(cmd, env=env, text=True, capture_output=True)
    print(result.stdout)
    if result.stderr:
        print("[STDERR]:", result.stderr)

    return result.returncode == 0

if __name__ == "__main__":
    success = test_mpi_execution()
    sys.exit(0 if success else 1)