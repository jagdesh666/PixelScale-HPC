"""
PixelScale HPC — FastAPI Backend Security & Integration Tests
"""
import asyncio
import httpx
from dashboard.backend.app import app


def api_request(method: str, url: str, **kwargs) -> httpx.Response:
    async def _call():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(_call())


def test_system_info():
    res = api_request("GET", "/api/system-info")
    assert res.status_code == 200
    data = res.json()
    assert "logical_cores" in data
    assert data["engine_ready"] is True


def test_overview_and_settings():
    assert api_request("GET", "/api/overview").status_code == 200
    assert api_request("GET", "/api/settings").status_code == 200


def test_prevent_path_traversal_batch():
    res = api_request(
        "POST",
        "/api/process-batch",
        json={
            "input_subdir": "../../Windows/System32",
            "filter_name": "sobel",
            "mpi_processes": 2,
            "omp_threads": 2,
        },
    )
    assert res.status_code == 400


def test_reject_invalid_file_upload():
    res = api_request(
        "POST",
        "/api/process-image",
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
        data={"mode": "hybrid", "filter_name": "sobel"},
    )
    assert res.status_code == 400