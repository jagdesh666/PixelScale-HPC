import os

files = {
'dashboard/backend/__init__.py': '',

'dashboard/backend/app.py': '''"""
PixelScale HPC — FastAPI Backend & Secure C++ Engine Orchestration Layer
"""

import os
import sys
import uuid
import json
import time
import shutil
import ctypes
import platform
import threading
import subprocess
from datetime import datetime
from typing import Dict, List, Optional, Literal
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

# -----------------------------------------------------------------------------
# Path & Security Configuration
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENGINE_BIN = PROJECT_ROOT / "build" / "bin" / "pixelscale_engine.exe"
MPIEXEC_BIN = Path(shutil.which("mpiexec") or r"C:\\Program Files\\Microsoft MPI\\Bin\\mpiexec.exe")

WORKSPACE_DIR = PROJECT_ROOT / "dashboard" / "workspace"
UPLOAD_DIR = WORKSPACE_DIR / "uploads"
OUTPUT_DIR = WORKSPACE_DIR / "outputs"
JOBS_FILE = WORKSPACE_DIR / "jobs_history.json"
CONFIG_FILE = PROJECT_ROOT / "config" / "default_config.json"
BENCHMARK_CSV = PROJECT_ROOT / "benchmark" / "reports" / "benchmark_results.csv"
BENCHMARK_JSON = PROJECT_ROOT / "benchmark" / "reports" / "benchmark_results.json"

for d in [WORKSPACE_DIR, UPLOAD_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB safety limit
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}

app = FastAPI(title="PixelScale HPC API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# In-Memory Active Process & Job Registry (Persisted to JSON)
# -----------------------------------------------------------------------------
jobs_lock = threading.Lock()
active_processes: Dict[str, subprocess.Popen] = {}
jobs_db: Dict[str, dict] = {}

def load_jobs():
    if JOBS_FILE.exists():
        try:
            with open(JOBS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                jobs_db.update(data)
        except Exception:
            pass

def save_jobs():
    with open(JOBS_FILE, "w", encoding="utf-8") as f:
        json.dump(jobs_db, f, indent=2)

load_jobs()

# -----------------------------------------------------------------------------
# Pydantic Models
# -----------------------------------------------------------------------------
class BenchmarkRequest(BaseModel):
    mode: Literal["sequential", "openmp", "mpi", "hybrid"] = "hybrid"
    mpi_processes: int = Field(default=4, ge=1, le=16)
    omp_threads: int = Field(default=2, ge=1, le=16)
    width: int = Field(default=2048, ge=128, le=20000)
    height: int = Field(default=2048, ge=128, le=20000)
    filter_name: Literal["sobel", "gaussian", "box", "laplacian", "sharpen", "emboss"] = "sobel"
    partition: Literal["row", "tile"] = "tile"
    tile_size: int = Field(default=256, ge=32, le=2048)
    schedule: Literal["static", "dynamic", "guided"] = "static"
    iterations: int = Field(default=3, ge=1, le=10)

class BatchRequest(BaseModel):
    input_subdir: str = "examples/batch_input"
    filter_name: Literal["sobel", "gaussian", "box", "laplacian", "sharpen", "emboss"] = "sobel"
    mpi_processes: int = Field(default=4, ge=1, le=16)
    omp_threads: int = Field(default=2, ge=1, le=16)
    recursive: bool = False

class SettingsPayload(BaseModel):
    execution: dict
    partitioning: dict
    processing: dict
    benchmark: dict

# -----------------------------------------------------------------------------
# Hardware Discovery Helper
# -----------------------------------------------------------------------------
def get_system_specs():
    ram_total_gb = 0.0
    ram_avail_gb = 0.0
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong)
            ]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        ram_total_gb = round(stat.ullTotalPhys / (1024**3), 2)
        ram_avail_gb = round(stat.ullAvailPhys / (1024**3), 2)
    except Exception:
        pass

    return {
        "os": platform.platform(),
        "processor": platform.processor() or "x86_64 CPU",
        "logical_cores": os.cpu_count() or 1,
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_avail_gb,
        "engine_ready": ENGINE_BIN.exists(),
        "mpi_ready": MPIEXEC_BIN.exists(),
        "engine_path": str(ENGINE_BIN),
        "mpiexec_path": str(MPIEXEC_BIN)
    }

# -----------------------------------------------------------------------------
# Background Job Runner (Safe Subprocess Execution without Shell)
# -----------------------------------------------------------------------------
def execute_hpc_job(job_id: str, cmd: List[str], json_metrics_path: Optional[Path] = None, timeout_sec: int = 300):
    with jobs_lock:
        jobs_db[job_id]["status"] = "running"
        jobs_db[job_id]["started_at"] = datetime.now().isoformat()
        save_jobs()

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            shell=False  # Strictly prevent shell command injection
        )
        with jobs_lock:
            active_processes[job_id] = proc

        stdout, stderr = proc.communicate(timeout=timeout_sec)

        metrics = {}
        if json_metrics_path and json_metrics_path.exists():
            with open(json_metrics_path, "r", encoding="utf-8") as jf:
                metrics = json.load(jf)

        with jobs_lock:
            active_processes.pop(job_id, None)
            if jobs_db[job_id]["status"] == "cancelled":
                pass
            elif proc.returncode == 0:
                jobs_db[job_id]["status"] = "completed"
            else:
                jobs_db[job_id]["status"] = "failed"
            jobs_db[job_id]["finished_at"] = datetime.now().isoformat()
            jobs_db[job_id]["stdout"] = stdout
            jobs_db[job_id]["stderr"] = stderr
            jobs_db[job_id]["metrics"] = metrics
            save_jobs()

    except subprocess.TimeoutExpired:
        proc.kill()
        with jobs_lock:
            active_processes.pop(job_id, None)
            jobs_db[job_id]["status"] = "failed"
            jobs_db[job_id]["stderr"] = f"Execution timed out after {timeout_sec}s."
            jobs_db[job_id]["finished_at"] = datetime.now().isoformat()
            save_jobs()
    except Exception as ex:
        with jobs_lock:
            active_processes.pop(job_id, None)
            jobs_db[job_id]["status"] = "failed"
            jobs_db[job_id]["stderr"] = str(ex)
            jobs_db[job_id]["finished_at"] = datetime.now().isoformat()
            save_jobs()

# -----------------------------------------------------------------------------
# API Endpoints
# -----------------------------------------------------------------------------
@app.get("/api/system-info")
def api_system_info():
    return get_system_specs()

@app.get("/api/overview")
def api_overview():
    with jobs_lock:
        all_jobs = list(jobs_db.values())
    completed = [j for j in all_jobs if j.get("status") == "completed"]
    failed = [j for j in all_jobs if j.get("status") == "failed"]
    running = [j for j in all_jobs if j.get("status") == "running"]

    total_mp = 0.0
    total_images = 0
    for j in completed:
        m = j.get("metrics", {})
        if j.get("type") == "batch":
            total_images += m.get("completed", 0)
            total_mp += m.get("total_megapixels", 0.0)
        elif m:
            total_images += 1
            total_mp += m.get("megapixels", 0.0)

    latest_bench = None
    if BENCHMARK_JSON.exists():
        with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
            bdata = json.load(f)
            results = bdata.get("results", [])
            if results:
                latest_bench = max(results, key=lambda r: r.get("speedup", 0))

    config_data = {}
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            config_data = json.load(f)

    return {
        "total_processed_images": total_images,
        "total_processed_megapixels": round(total_mp, 2),
        "completed_jobs": len(completed),
        "failed_jobs": len(failed),
        "running_jobs": len(running),
        "recent_jobs": sorted(all_jobs, key=lambda x: x.get("created_at", ""), reverse=True)[:8],
        "latest_best_benchmark": latest_bench,
        "current_config": config_data
    }

@app.post("/api/process-image")
async def api_process_image(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    mode: Literal["sequential", "openmp", "mpi", "hybrid"] = Form("hybrid"),
    mpi_processes: int = Form(4, ge=1, le=16),
    omp_threads: int = Form(2, ge=1, le=16),
    filter_name: Literal["sobel", "gaussian", "box", "laplacian", "sharpen", "emboss"] = Form("sobel"),
    partition: Literal["row", "tile"] = Form("tile"),
    tile_size: int = Form(256, ge=32, le=2048),
    schedule: Literal["static", "dynamic", "guided"] = Form("static"),
    border: Literal["replicate", "reflect", "constant"] = Form("replicate"),
    kernel_size: int = Form(3, ge=3, le=15),
    sigma: float = Form(1.2, ge=0.1, le=10.0)
):
    if not ENGINE_BIN.exists():
        raise HTTPException(status_code=500, detail="C++ Engine binary not compiled.")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file format: {ext}")

    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 100 MB limit.")

    job_id = str(uuid.uuid4())[:8]
    in_filename = f"{job_id}_input{ext}"
    out_filename = f"{job_id}_output.png"
    in_path = UPLOAD_DIR / in_filename
    out_path = OUTPUT_DIR / out_filename
    metrics_path = WORKSPACE_DIR / f"{job_id}_metrics.json"

    with open(in_path, "wb") as f:
        f.write(contents)

    eff_procs = 1 if mode in ("sequential", "openmp") else mpi_processes
    eff_threads = 1 if mode in ("sequential", "mpi") else omp_threads
    if kernel_size % 2 == 0:
        kernel_size += 1

    cmd = [
        str(MPIEXEC_BIN), "-n", str(eff_procs), str(ENGINE_BIN),
        "--input", str(in_path),
        "--output", str(out_path),
        "--filter", filter_name,
        "--mode", mode,
        "--threads", str(eff_threads),
        "--partition", partition,
        "--tile-size", str(tile_size),
        "--schedule", schedule,
        "--border", border,
        "--kernel-size", str(kernel_size),
        "--sigma", str(sigma),
        "--json-out", str(metrics_path)
    ]

    with jobs_lock:
        jobs_db[job_id] = {
            "job_id": job_id,
            "type": "single_image",
            "status": "queued",
            "created_at": datetime.now().isoformat(),
            "input_file": in_filename,
            "output_file": out_filename,
            "config": {
                "mode": mode, "mpi_processes": eff_procs, "omp_threads": eff_threads,
                "filter": filter_name, "partition": partition, "tile_size": tile_size
            },
            "metrics": {},
            "stdout": "",
            "stderr": ""
        }
        save_jobs()

    background_tasks.add_task(execute_hpc_job, job_id, cmd, metrics_path)
    return {"job_id": job_id, "status": "queued"}

@app.post("/api/process-batch")
def api_process_batch(req: BatchRequest, background_tasks: BackgroundTasks):
    # Prevent unauthorized filesystem traversal: lock batch folder inside project root
    target_in = (PROJECT_ROOT / req.input_subdir).resolve()
    if not str(target_in).startswith(str(PROJECT_ROOT.resolve())) or not target_in.exists():
        raise HTTPException(status_code=400, detail="Invalid or unauthorized batch directory path.")

    job_id = str(uuid.uuid4())[:8]
    batch_out = OUTPUT_DIR / f"batch_{job_id}"
    batch_out.mkdir(parents=True, exist_ok=True)
    metrics_path = WORKSPACE_DIR / f"{job_id}_batch_metrics.json"

    cmd = [
        str(MPIEXEC_BIN), "-n", str(req.mpi_processes), str(ENGINE_BIN),
        "--input-dir", str(target_in),
        "--output-dir", str(batch_out),
        "--filter", req.filter_name,
        "--threads", str(req.omp_threads),
        "--json-out", str(metrics_path)
    ]
    if req.recursive:
        cmd.append("--recursive")

    with jobs_lock:
        jobs_db[job_id] = {
            "job_id": job_id,
            "type": "batch",
            "status": "queued",
            "created_at": datetime.now().isoformat(),
            "input_dir": req.input_subdir,
            "output_dir": f"batch_{job_id}",
            "config": req.model_dump(),
            "metrics": {},
            "stdout": "",
            "stderr": ""
        }
        save_jobs()

    background_tasks.add_task(execute_hpc_job, job_id, cmd, metrics_path)
    return {"job_id": job_id, "status": "queued"}

@app.post("/api/benchmark")
def api_run_benchmark(req: BenchmarkRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())[:8]
    metrics_path = WORKSPACE_DIR / f"{job_id}_bench.json"

    eff_procs = 1 if req.mode in ("sequential", "openmp") else req.mpi_processes
    eff_threads = 1 if req.mode in ("sequential", "mpi") else req.omp_threads

    cmd = [
        str(MPIEXEC_BIN), "-n", str(eff_procs), str(ENGINE_BIN),
        "--synth", str(req.width), str(req.height),
        "--filter", req.filter_name,
        "--mode", req.mode,
        "--threads", str(eff_threads),
        "--partition", req.partition,
        "--tile-size", str(req.tile_size),
        "--schedule", req.schedule,
        "--benchmark",
        "--iterations", str(req.iterations),
        "--json-out", str(metrics_path)
    ]

    with jobs_lock:
        jobs_db[job_id] = {
            "job_id": job_id,
            "type": "benchmark",
            "status": "queued",
            "created_at": datetime.now().isoformat(),
            "config": req.model_dump(),
            "metrics": {},
            "stdout": "",
            "stderr": ""
        }
        save_jobs()

    background_tasks.add_task(execute_hpc_job, job_id, cmd, metrics_path)
    return {"job_id": job_id, "status": "queued"}

@app.get("/api/jobs")
def api_list_jobs():
    with jobs_lock:
        return sorted(list(jobs_db.values()), key=lambda x: x.get("created_at", ""), reverse=True)

@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str):
    with jobs_lock:
        if job_id not in jobs_db:
            raise HTTPException(status_code=404, detail="Job not found")
        return jobs_db[job_id]

@app.delete("/api/jobs/{job_id}")
def api_cancel_job(job_id: str):
    with jobs_lock:
        if job_id not in jobs_db:
            raise HTTPException(status_code=404, detail="Job not found")
        proc = active_processes.get(job_id)
        if proc:
            proc.terminate()
            jobs_db[job_id]["status"] = "cancelled"
            jobs_db[job_id]["finished_at"] = datetime.now().isoformat()
            save_jobs()
            return {"status": "cancelled", "job_id": job_id}
        return {"status": jobs_db[job_id]["status"], "job_id": job_id}

@app.get("/api/analytics")
def api_analytics():
    suite_data = {"hardware": get_system_specs(), "results": []}
    if BENCHMARK_JSON.exists():
        with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
            suite_data = json.load(f)

    # Also append any interactive benchmark jobs run from the UI
    with jobs_lock:
        ui_benchmarks = [
            {
                "experiment_label": f"UI: {j['config']['mode'].upper()} ({j['config']['mpi_processes']}x{j['config']['omp_threads']})",
                **j["metrics"],
                "suite": "interactive"
            }
            for j in jobs_db.values()
            if j.get("type") == "benchmark" and j.get("status") == "completed" and j.get("metrics")
        ]

    return {
        "hardware": suite_data.get("hardware", {}),
        "suite_results": suite_data.get("results", []),
        "interactive_results": ui_benchmarks
    }

@app.get("/api/analytics/download/{fmt}")
def api_download_analytics(fmt: Literal["csv", "json"]):
    target = BENCHMARK_CSV if fmt == "csv" else BENCHMARK_JSON
    if not target.exists():
        raise HTTPException(status_code=404, detail="Benchmark report not generated yet.")
    return FileResponse(target, filename=target.name)

@app.get("/api/files/{folder}/{filename}")
def api_serve_file(folder: Literal["uploads", "outputs"], filename: str):
    safe_dir = (UPLOAD_DIR if folder == "uploads" else OUTPUT_DIR).resolve()
    target = (safe_dir / filename).resolve()
    if not str(target).startswith(str(safe_dir)) or not target.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(target)

@app.get("/api/settings")
def api_get_settings():
    if not CONFIG_FILE.exists():
        return {}
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

@app.put("/api/settings")
def api_update_settings(payload: SettingsPayload):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(payload.model_dump(), f, indent=2)
    return {"status": "updated"}
'''
}

for path, content in files.items():
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f'[CREATED] {path}')

print('\\n[SUCCESS] Phase 9A FastAPI Backend ready!')