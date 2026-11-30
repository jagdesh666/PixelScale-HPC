"""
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

    print("\n[READY] Open http://localhost:5173 in your browser. Press Ctrl+C to stop both servers.\n")
    try:
        while True:
            time.sleep(1)
            if backend.poll() is not None or frontend.poll() is not None:
                break
    except KeyboardInterrupt:
        print("\n[+] Shutting down servers...")
    finally:
        backend.terminate()
        frontend.terminate()

if __name__ == "__main__":
    main()
