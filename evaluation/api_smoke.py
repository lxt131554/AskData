"""Two extra requests outside benchmark scoring, through the real ASGI application."""
import os
from fastapi.testclient import TestClient
from backend.main import app, SESSION
from evaluation.common import cases, save, matches
from evaluation.data.build import require


def run():
    require(os.getenv("ASKDATA_LOCAL_MODEL") == "llama3:8b" and os.getenv("ASKDATA_RETRIEVER") == "onnx",
            "Use the local llama3:8b and ONNX settings only.")
    results = []
    with TestClient(app) as api:
        for index in (7, 10):
            q = cases()[index]
            res = api.post("/query", json={"question": q["question"]})
            data = res.json()
            headers = {SESSION: res.headers[SESSION]}
            history = api.get("/session", headers=headers).json()["history"]
            require(history[-1]["trace_id"] == data["trace_id"] == res.headers["X-Trace-Id"], "trace")
            require(api.delete("/session", headers=headers).status_code == 204, "delete")
            require(api.get("/session", headers=headers).status_code == 404, "history still available")
            results.append(dict(id=q["id"], model="llama3:8b", http=res.status_code, exit=data["exit_reason"],
                                sql=data.get("sql"), rows=data["rows"][:2], matches=matches(q, data),
                                trace_session_and_delete=True, metrics=data["metrics"]))
    save("api_repeat.json", results)
    print(results)


if __name__ == "__main__":
    run()

