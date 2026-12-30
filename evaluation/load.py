"""Deterministic backpressure drill. No server sockets, external calls or model costs."""
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

from fastapi.testclient import TestClient

from backend.main import create_app
from backend.service import QueryService


def run():
    limit, extra = 4, 20
    saturated, release, lock = Event(), Event(), Lock()
    calls = 0

    def mock_pipeline(question, *, verbose):
        nonlocal calls
        with lock:
            calls += 1
            if calls == limit:
                saturated.set()
        if not release.wait(15):
            raise TimeoutError("test barrier")
        return {"success": True, "analysis": "fixture", "result": {
            "sql": "SELECT 1", "rows": [[1]], "columns": ["1"], "truncated": False,
        }}

    app = create_app(runner=mock_pipeline, service=QueryService(limit=limit))
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=limit + extra) as pool:
        def send():
            started = time.perf_counter()
            r = client.post("/query", json={"question": "Load fixture"})
            return r, (time.perf_counter() - started) * 1000

        initial = [pool.submit(send) for _ in range(limit)]
        try:
            if not saturated.wait(10):
                raise RuntimeError("could not fill slots")
            overflow = [pool.submit(send) for _ in range(extra)]
            rejected = [future.result(timeout=10) for future in overflow]
            busy = client.get("/metrics").json()
            health = client.get("/health").status_code
        finally:
            release.set()
        admitted = [future.result(timeout=10) for future in initial]
        recovery = [pool.submit(send) for _ in range(limit)]
        recovered = [future.result(timeout=10) for future in recovery]
        final = client.get("/metrics").json()
    if not (
        all(r.status_code == 429 and r.headers["Retry-After"] == "1" for r, _ in rejected)
        and all(r.status_code == 200 and r.json()["success"] for r, _ in admitted + recovered)
        and health == 200 and calls == 2 * limit and busy["peak"] == busy["active"] == limit
        and final["active"] == 0 and final["rejected"] == extra
        and final["completed"] == 2 * limit
    ):
        raise RuntimeError("unexpected admission result")
    latencies = sorted(t for _, t in rejected)
    return {
        "scenario": "FastAPI TestClient with a blocking mock pipeline. Four queries held until overflow ends.",
        "limit": limit, "first_wave": limit + extra, "first_accepted": len(admitted),
        "http_429": len(rejected), "peak_active": busy["peak"], "health_status_while_busy": health,
        "recovery_accepted": len(recovered), "pipeline_invocations": calls,
        "active_after": final["active"],
        "rejection_p50_ms": round(latencies[math.ceil(extra * 0.5) - 1], 3),
        "rejection_p95_ms": round(latencies[math.ceil(extra * 0.95) - 1], 3),
        "limitations": "One controlled burst, in-process latency. No production QPS or LLM latency estimate.",
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
