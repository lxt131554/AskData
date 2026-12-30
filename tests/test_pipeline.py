"""Contract, routing and evaluation regression tests. No model/network needed."""
import json
from unittest.mock import Mock
import pytest
from backend.core.runtime import RunContext, current_context
from backend.cot.cot_generator import _parse_cot_output, InvalidPlan
from backend.cot.schema_graph import build_schema_graph
from backend.validation import full_repair as pipeline
from backend.validation.repair_pipeline import fingerprint
from backend.validation.result_validator import _parse_validation, InvalidVerdict
from evaluation.common import matches
from evaluation.controls import exact_probability

HITS = [{"table_name": "Track", "field_name": "TrackId"}]
PLAN = dict(database="chinook", objects=["Track.TrackId"], instruction="count", output="one")
RESULT = dict(success=True, sql="SELECT COUNT(*) FROM Track", rows=[[3503]], columns=["n"],
              row_count=1, error=None, error_code=None, truncated=False)
PASS = {"verdict": "pass", "reason": "OK"}


def fail(module):
    return dict(verdict="fail", callback_module=module, error_stage="stage",
                problem="wrong", suggestion="fix here")


@pytest.fixture
def chain(monkeypatch):
    monkeypatch.delenv("ASKDATA_SQL_ALLOWLIST", raising=False)
    for name, value in [("_retrieve", HITS), ("generate_cot", PLAN),
                        ("run_sql_with_retry", RESULT), ("validate_result", PASS),
                        ("summarize_result", "summary")]:
        monkeypatch.setattr(pipeline, name, Mock(return_value=value))
    return pipeline


def test_plan_references_graph_and_database(chain):
    graph = build_schema_graph(HITS)
    assert _parse_cot_output(json.dumps(PLAN), graph) == PLAN
    for change in [dict(database="other"), dict(objects=["Artist.Name"]),
                   dict(objects=["Track.nope"]), dict(objects=[]), dict(objects="Track"),
                   dict(output="   "), dict(extra="bad"), dict(instruction=1)]:
        with pytest.raises(InvalidPlan):
            _parse_cot_output(json.dumps({**PLAN, **change}), graph)


def test_validation_contract():
    assert _parse_validation(json.dumps(PASS)) == PASS
    for obj in [None, [], {}, {"verdict": "pass"}, {"verdict": "pass", "reason": " "},
                fail("something"), {**fail("sql_execution"), "suggestion": None}]:
        with pytest.raises(InvalidVerdict):
            _parse_validation(json.dumps(obj))


@pytest.mark.parametrize("change", [
    {"rows": [[1, 2]]}, {"row_count": 123}, {"error": "failed"},
    {"columns": []}, {"truncated": "false"}, {"error_code": "bad"},
])
def test_inconsistent_results_stop_before_judge(chain, change):
    chain.run_sql_with_retry.return_value = {**RESULT, **change}
    assert chain.run_with_validation("q", verbose=False)["exit_reason"] == "invalid_result"
    chain.validate_result.assert_not_called()
    chain.summarize_result.assert_not_called()


def test_bad_plans_do_not_trigger_sql(chain):
    chain.generate_cot.side_effect = InvalidPlan("format")
    assert chain.run_with_validation("q", verbose=False)["exit_reason"] == "invalid_plan"
    assert chain.generate_cot.call_count == 2
    chain.run_sql_with_retry.assert_not_called()


def test_retrieval_fault_widens_only_on_explicit_feedback(chain):
    chain.validate_result.side_effect = [fail("schema_retrieval"), fail("schema_retrieval"), PASS]
    assert chain.run_with_validation("q", verbose=False)["success"]
    assert [call.kwargs["level"] for call in chain._retrieve.call_args_list] == [0, 1, 2]
    assert chain.generate_cot.call_count == 3
    assert chain.summarize_result.call_count == 1


def test_upstream_reuse_and_hints(chain):
    chain.validate_result.side_effect = [fail("cot_generation"), fail("sql_generation"), PASS]
    out = chain.run_with_validation("q", verbose=False)
    assert out["metrics"]["stages"] == dict(retrieval=1, planner=2, sql=3, validator=3, summarizer=1)
    assert chain.generate_cot.call_args.kwargs["repair_hint"] == "fix here"
    feedback = chain.run_sql_with_retry.call_args.kwargs["error_feedback"]
    assert feedback["sql"] == RESULT["sql"] and "fix here" in feedback["error"]


def test_deadline_and_unexpected_error_never_leak_raw_body(chain):
    assert chain.run_with_validation("q", context=RunContext(timeout_s=0))["exit_reason"] == "deadline"
    chain._retrieve.assert_not_called()
    chain._retrieve.side_effect = RuntimeError("private body")
    out = chain.run_with_validation("q", verbose=False)
    assert out["exit_reason"] == "retrieval_error"
    assert "private body" not in json.dumps(out) and current_context() is None


def test_normalized_fingerprint_keeps_literals():
    assert fingerprint("select TrackId from Track;") == fingerprint("SELECT trackid FROM track -- x")
    assert fingerprint("SELECT 'A'") != fingerprint("SELECT 'a'")


def test_row_comparator():
    item = {"expected": [[1], [1], [2.0]], "ordered": False}
    result = {**RESULT, "rows": [[2.00000001], [1], [1]]}
    assert matches(item, result)
    assert not matches({**item, "ordered": True}, result)
    assert not matches(item, {**result, "rows": [[1], [2]]})
    assert not matches(item, {**result, "truncated": True})
    assert not matches(item, {**result, "success": False})


def test_random_table_control():
    assert exact_probability(4, 2, 2) == 1/6
    assert exact_probability(4, 2, 1) == 0
    assert exact_probability(0, 0, 0) == 1

