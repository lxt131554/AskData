"""Offline protocol checks only. Never open a model connection or a run directory."""
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

import config
from phase2 import bench, pipeline


PLAN = json.dumps(dict(database="chinook", objects=["Track.TrackId"],
                       instruction="count rows", output="one integer"))
SQL = "SELECT COUNT(*) FROM Track"
BAD = "SELECT missing_column FROM Track"
PASS = json.dumps(dict(verdict="pass", reason="count matches request"))
FAIL = json.dumps(dict(verdict="fail", error_stage="SQL generation", problem="incorrect",
                       callback_module="sql_generation", suggestion="change SQL"))
QUESTION = "How many tracks are there?"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    # P0 transport and trajectory tests use the original business switches.
    for name in ("ASKDATA_TABLE_ANSWER", "ASKDATA_RESULT_CHECKS", "ASKDATA_QUESTION_PLAN"):
        monkeypatch.setenv(name, "0")
    def blocked(*args, **kwargs):
        pytest.fail("Unexpected transport or SDK client access")

    monkeypatch.setattr(httpx.Client, "send", blocked)
    monkeypatch.setattr(pipeline.llm, "_client", blocked)
    monkeypatch.setattr(pipeline, "loopback", blocked)
    monkeypatch.setattr(pipeline.llm, "_circuits", {})
    monkeypatch.setattr(pipeline.flow, "_retrieve", lambda *a, **kw: [
        dict(table_name="Track", field_name="TrackId")])
    monkeypatch.setenv("ASKDATA_LOCAL_MODEL", "offline")
    monkeypatch.setenv("ASKDATA_RETRIEVER", "onnx")
    for k in list(os.environ):
        if k.startswith("ASKDATA_SQL_") or k in ("OPENAI_API_BASE", "OPENAI_BASE_URL", "OPENAI_PROXY"):
            monkeypatch.delenv(k)


@pytest.mark.parametrize("params", [
    ["../bad"], ["valid", "--pilot", "a/b"], ["valid", "--groups", ""],
    ["valid", "--groups", "GG"], ["valid", "--groups", "I"],
    ["valid", "--limit", "25"], ["valid", "--limit", "0"],
    ["valid", "--split", "test"], ["valid", "--split", "test", "--pilot", "p", "--limit", "2"],
    ["valid", "--provider", "openai", "--model", "example"],
    ["valid", "--provider", "deepseek", "--max-calls", "5"],
    ["valid", "--provider", "deepseek", "--model", "example", "--max-calls", "-1"],
    ["valid", "--model", "sk-example"], ["valid", "--max-calls", "0"],
])
def test_reject_unsafe_arguments(params):
    with pytest.raises(SystemExit) as error:
        bench.args_for(params)
    assert error.value.code == 2


def cloud_args(provider="openai"):
    return bench.args_for(["dev_example", "--provider", provider, "--model", "example",
                           "--max-calls", "5", "--groups", "AEFGHO"])


@pytest.fixture
def metadata_stub(monkeypatch):
    monkeypatch.setattr(bench, "verify", lambda **kw: {"files": {}})
    monkeypatch.setattr(config, "DB_NAME", "chinook")
    monkeypatch.setattr(config, "DB_PATH", str(bench.ROOT / "data/chinook.db"))
    monkeypatch.setattr(config, "PROVIDERS", {
        p: {"key_env_var": p.upper() + "_API_KEY", "api_key": "offline-placeholder"}
        for p in ("openai", "deepseek")
    })


@pytest.mark.parametrize("provider,key", [("openai", None), ("openai", ""), ("deepseek", "  ")])
def test_cloud_rejects_missing_or_blank_key_before_any_transport(metadata_stub, provider, key):
    config.PROVIDERS[provider]["api_key"] = key
    with pytest.raises(SystemExit, match="Missing " + provider.upper() + "_API_KEY"):
        bench.metadata(cloud_args(provider))


@pytest.mark.parametrize("env", ["OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_PROXY"])
def test_cloud_rejects_endpoint_overrides(metadata_stub, monkeypatch, env):
    monkeypatch.setenv(env, "https://example.invalid")
    with pytest.raises(SystemExit, match="custom endpoint"):
        bench.metadata(cloud_args())


def test_rejects_unfrozen_database_or_sql_override(metadata_stub, monkeypatch):
    monkeypatch.setattr(config, "DB_NAME", "other")
    with pytest.raises(SystemExit, match="Chinook only"):
        bench.metadata(cloud_args())
    monkeypatch.setattr(config, "DB_NAME", "chinook")
    monkeypatch.setenv("ASKDATA_SQL_MAX_ROWS", "1")
    with pytest.raises(SystemExit, match="Unset ASKDATA_SQL"):
        bench.metadata(cloud_args())


@pytest.mark.parametrize("split,count", [("dev", 24), ("test", 60)])
def test_projection_whitelist_and_frozen_digest(split, count):
    path = bench.P / (split + ".jsonl")
    assert bench.digest(path) == bench.QUESTION_HASH[split]
    rows = bench.rows(path)
    assert len(rows) == len({r["id"] for r in rows}) == count
    assert all(set(r) == {"id", "question"} and r["question"].strip() for r in rows)


def test_label_injected_into_projection_rejected(metadata_stub, monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "P", tmp_path)
    (tmp_path / "dev.jsonl").write_text(
        json.dumps(dict(id="D001", question=QUESTION, expected=[[1]])) + "\n", encoding="utf8")
    with pytest.raises(SystemExit, match="Changed question projection"):
        bench.metadata(cloud_args())


def test_quota_is_reserved_before_cloud_call_and_persists_across_resume(monkeypatch, tmp_path):
    path = tmp_path / "dispatch.jsonl"
    quota = bench.Quota(path, cap=1)
    quota.active = ("D001", "A")

    def fake_call(*args, **kwargs):
        assert bench.rows(path)[0]["key"] == ["D001", "A"]
        raise httpx.HTTPStatusError("offline", request=httpx.Request("POST", "https://example.invalid"),
                                    response=httpx.Response(429))

    client = SimpleNamespace(invoke=Mock(side_effect=fake_call))
    monkeypatch.setattr(pipeline.llm, "_client", lambda *a: client)
    req = pipeline.Request(("openai", "example"), "A", None, quota.reserve)
    result = req.measure(QUESTION)
    assert not result["success"] and result["exit"] == "HTTPStatusError"
    assert not result["attempts"] and quota.full()
    failed, = result["calls"]
    assert failed["http_status"] == 429 and failed["ms"] >= 0
    assert failed["input_tokens"] is failed["output_tokens"] is None
    resumed = bench.Quota(path, cap=1)
    assert resumed.full()
    req = pipeline.Request(("openai", "example"), "A", None, resumed.reserve)
    with pytest.raises(RuntimeError, match="run_call_cap"):
        req.model("coder").invoke("offline")
    assert not req.calls and len(bench.rows(path)) == client.invoke.call_count == 1


def test_h_cannot_dispatch_a_retry_after_consuming_run_quota(monkeypatch, tmp_path):
    path = tmp_path / "dispatch.jsonl"
    quota = bench.Quota(path, cap=1)
    quota.active = ("D001", "H")
    client = SimpleNamespace(invoke=Mock(side_effect=httpx.ReadTimeout("offline")))
    monkeypatch.setattr(pipeline.llm, "_client", lambda *a: client)
    row = pipeline.Request(("openai", "example"), "H", None, quota.reserve).measure(QUESTION)
    assert not row["success"] and row["exit"] == "model_error"
    assert len(bench.rows(path)) == len(row["calls"]) == client.invoke.call_count == 1
    assert row["calls"][0]["error"] == "ReadTimeout"
    # The context reserves the retry before the run-wide quota refuses it.
    # Context calls are therefore not a billing counter.
    assert row["metrics"]["calls"] == 2
    assert row["trace"][-1]["exception_type"] == "RuntimeError"


def scripted(monkeypatch, group, replies):
    """Inject native response bodies only. Run the real planner, judge and read-only SQL."""
    replies = iter(replies)
    payloads = []

    def post(path, json, timeout):
        assert path == "/api/chat" and timeout > 0
        payloads.append(json)
        response = next(replies)
        if isinstance(response, Exception):
            raise response
        data = {"message": {"content": response}, "model": "offline", "done_reason": "stop",
                "prompt_eval_count": 9, "eval_count": 4, "prompt_eval_duration": 21, "eval_duration": 33}
        return httpx.Response(200, json=data, request=httpx.Request("POST", "https://example.invalid"))

    monkeypatch.setattr(pipeline, "loopback", lambda: SimpleNamespace(post=post))
    reserve = Mock()
    row = pipeline.Request(("local", "offline"), group, None, reserve).measure(QUESTION)
    assert reserve.call_count == len(payloads) == len(row["calls"])
    return row, payloads


def test_g_and_h_differ_on_identical_transient_failure(monkeypatch):
    def fault():
        return [httpx.ReadTimeout("scripted"), PLAN, SQL, PASS, "counted"]

    g, g_payloads = scripted(monkeypatch, "G", fault())
    h, h_payloads = scripted(monkeypatch, "H", fault())
    assert g_payloads[0] == h_payloads[0] == h_payloads[1]
    assert g["exit"] == "model_error" and not g["success"] and len(g["calls"]) == 1
    assert g["metrics"]["retries"] == 0 and g["metrics"]["max_calls"] == 32
    assert h["success"] and h["metrics"]["retries"] == 1
    assert h["metrics"]["max_calls"] == pipeline.BUDGET["max_calls"]
    assert [c["role"] for c in h["calls"]] == ["planner", "planner", "coder", "validator", "summarizer"]
    assert h["calls"][0]["error"] == "ReadTimeout" and h["calls"][0]["input_tokens"] is None
    assert h["metrics"]["failures"] == 1 and h["metrics"]["estimated_tokens"] > 0
    assert h["metrics"]["tokens"] == 4 * (9 + 4) + h["metrics"]["estimated_tokens"]
    assert h["attempts"][0]["executed"] and h["attempts"][0]["verdict"] == "pass"
    assert h["schemas"][0]["tables"] == ["Track"]
    for call, body in zip(h["calls"][1:], h_payloads[1:]):
        assert call["limit"] == body["options"]["num_predict"] == pipeline.CAPS[call["role"]]
        assert (call["input_tokens"], call["output_tokens"]) == (9, 4)
        assert (call["prefill_ns"], call["decode_ns"]) == (21, 33)
        assert body["options"]["seed"] == 42 and body["options"]["temperature"] == 0
        assert ("format" in body) == (call["role"] in {"planner", "validator"})


def test_repeated_failed_sql_stops_before_second_execution_in_h(monkeypatch):
    script = [PLAN, BAD, BAD, SQL, PASS, "counted"]
    execute = Mock(wraps=pipeline.execute_sql)
    monkeypatch.setattr(pipeline, "execute_sql", execute)
    h, _ = scripted(monkeypatch, "H", script)
    assert h["exit"] == "repeated_sql" and not h["success"] and execute.call_count == 1
    assert [a["error"] for a in h["attempts"]] == ["sql_execution", "repeated_sql"]
    assert [a["sql"] for a in h["attempts"]] == [BAD, BAD]
    assert all(not a["executed"] and a["verdict"] is None for a in h["attempts"])
    assert h["trace"][-1]["outcomes"] == ["sql_execution", "repeated_sql"]
    execute.reset_mock()
    g, _ = scripted(monkeypatch, "G", script)
    assert g["success"] and execute.call_count == 3
    assert [a["error"] for a in g["attempts"]] == ["sql_execution", "sql_execution", None]


def test_cross_round_duplicate_after_judge_rejection(monkeypatch):
    script = [PLAN, SQL, FAIL, SQL, PASS, "counted"]
    g, _ = scripted(monkeypatch, "G", script)
    h, _ = scripted(monkeypatch, "H", script)
    assert g["success"] and [a["verdict"] for a in g["attempts"]] == ["fail", "pass"]
    assert h["exit"] == "repeated_sql" and h["rounds_used"] == 1
    assert [a["executed"] for a in h["attempts"]] == [True, False]
    assert [a["verdict"] for a in h["attempts"]] == ["fail", None]
    assert h["attempts"][0]["callback"] == "sql_generation"
