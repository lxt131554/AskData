"""Offline regression tests for the original arm. No Chroma or model calls."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from phase2 import original


class Index:
    def __init__(self):
        self.bm25 = {"bm25": SimpleNamespace(get_scores=lambda tokens: []),
                     "ids": [], "metadatas": []}
        self.recall, self.reranks = [], []

    def vector_search(self, query, top_k):
        self.recall.append(top_k)
        return [dict(rank=i, source="vector", field_id=str(i), table_name=table,
                     field_name=table + "Id") for i, table in enumerate(("Artist", "Track"), 1)]

    def rerank(self, query, candidates, top_k):
        self.reranks.append(top_k)
        assert candidates[0]["rrf_score"] == pytest.approx(1 / 61)
        return candidates


def result(sql):
    return dict(sql=sql, success=True, columns=["v"], rows=[[1]], row_count=1, error=None)


def test_upstream_flow_retries_and_observations():
    index = Index()
    graphs, verdicts, calls, executed = [], [], [], []
    replies = iter([
        ("planner", "{}"), ("coder", "SELECT missing"),
        ("coder", "```sql\nSELECT 1;\n```"),
        ("validator", '{"verdict":"fail","callback_module":"schema_retrieval"}'),
        ("planner", "{}"), ("coder", "SELECT 2;"),
        ("validator", '{"verdict":"pass"}'), ("summarizer", "done"),
    ])

    def model(role):
        expected_role, text = next(replies)
        assert role == expected_role

        def invoke(prompt):
            calls.append(prompt.to_string())
            return AIMessage(content=text)

        return RunnableLambda(invoke)

    def execute(sql):
        executed.append(sql)
        if len(executed) == 1:
            return dict(result(sql), success=False, error="no such column: missing")
        return result(sql)

    old_path = sys.path.copy()
    old_module = sys.modules.get("backend.validation.full_repair")
    out = original.run_original("Count tracks", index, model, execute, graphs.append, verdicts.append)
    assert sys.path == old_path
    assert sys.modules.get("backend.validation.full_repair") is old_module
    assert executed == ["SELECT missing", "SELECT 1", "SELECT 2"]
    assert "no such column: missing" in calls[2]
    assert [v["verdict"] for v in verdicts] == ["fail", "pass"]
    assert len(graphs) == 2 and graphs[0] == graphs[1]
    # The original graph does not insert the Album bridge.
    assert {t["table_name"] for t in graphs[0]["tables"]} == {"Track", "Artist"}
    assert index.recall[1] == index.recall[0]
    assert index.reranks[1] == 2 * index.reranks[0]
    assert out["success"] and out["analysis"] == "done" and out["rounds_used"] == 1
    assert out["cot"] == {} and out["judge_reason"] == ""  # original loose parsing
    assert out["repair_history"][0]["callback_module"] == "schema_retrieval"


def test_original_exhaustion_preserves_failure_shape():
    responses = {"planner": "{}", "coder": "SELECT 1", "validator": "invalid JSON"}
    graphs, verdicts = [], []
    out = original.run_original(
        "q", Index(), lambda role: RunnableLambda(lambda p: AIMessage(content=responses[role])),
        result, graphs.append, verdicts.append,
    )
    assert len(graphs) == 1 and len(verdicts) == 3
    assert all(v["callback_module"] == "sql_generation" for v in verdicts)
    assert not out["success"] and out["rounds_used"] == 2
    assert len(out["repair_history"]) == 3 and "result" not in out


def test_parallel_runs_keep_separate_models_and_observers():
    barrier = Barrier(2, timeout=15)

    def run(label):
        verdicts = []

        def model(role):
            if role == "planner":
                barrier.wait()
            text = {"planner": "{}", "coder": "SELECT " + label, "summarizer": label,
                    "validator": json.dumps(dict(verdict="pass", reason=label))}[role]
            return RunnableLambda(lambda prompt: AIMessage(content=text))

        out = original.run_original(label, Index(), model, result, lambda g: g.clear(), verdicts.append)
        assert out["result"]["sql"] == "SELECT " + label
        assert [v["reason"] for v in verdicts] == [label]
        return out["analysis"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(run, ["1", "2"])) == ["1", "2"]


def test_bad_manifest_rejected_before_invoking_model(monkeypatch, tmp_path):
    manifest = json.loads(original._MANIFEST.read_text(encoding="utf-8-sig"))
    manifest["original_backend_sha256"]["backend/validation/full_repair.py"] = "0" * 64
    changed = tmp_path / "manifest.json"
    changed.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(original, "_MANIFEST", changed)
    with pytest.raises(ValueError, match="SHA-256 mismatch: backend/validation/full_repair.py"):
        original.run_original("q", Index(), pytest.fail, pytest.fail, pytest.fail, pytest.fail)


def test_frozen_schema_reused_without_sharing_mutable_samples():
    original._cached_schema.cache_clear()
    responses = {"planner": "{}", "coder": "SELECT 1", "validator": '{"verdict":"pass"}',
                 "summarizer": "done"}

    def run():
        graphs = []
        original.run_original(
            "q", Index(), lambda role: RunnableLambda(lambda p: AIMessage(content=responses[role])),
            result, graphs.append, lambda v: None,
        )
        return graphs[0]["tables"][0]["fields"][0]["sample_values"]

    first = run()
    assert first
    first.clear()
    assert run()
    assert original._cached_schema.cache_info().hits == 1
