"""All tests use stored trajectories or synthetic events. No clients or inference."""
import pytest

from experiments import cloud_fixed as cf


def trace(*roles, success=False, reason="failed"):
    return dict(id="unit", success=success, exit="success" if success else reason,
                calls=[dict(role=r, input_tokens=3, output_tokens=1) for r in roles])


def event(n, call, *, error=None, verdict="pass", end=None, match=True, blocked=False):
    return dict(n=n, call=call, judge_end=end or call + 1, executed=not error, error=error,
                match=match and not error, verdict=None if error else verdict, failed=[],
                truncated=False, gate={"action": "reject" if blocked else "accept", "warnings": []})


def test_no_candidate_and_missing_usage_stay_unresolved():
    row = trace("planner", "coder", reason="timeout")
    row["calls"][1]["output_tokens"] = None
    arms = {k: cf.project(k, [], row) for k in cf.fixed.LABELS}
    s = cf.summarize([dict(id="unit", arms=arms, attempts=[])], [])
    assert s["no_candidate"] == ["unit"]
    for arm in s["arms"].values():
        assert arm["calls"] == 2 and arm["unreleased"] == 1 and arm["matched"] == 0
        assert arm["known_tokens"] == 7 and arm["tokens"] is None and arm["missing_usage_calls"] == 1


def test_retry_only_follows_actual_sql_execution_error():
    row = trace("planner", "coder", "coder", "validator", "summarizer", success=True)
    seq = [event(1, 2, error="sql_execution"), event(2, 3)]
    assert cf.project("first", seq, row)["calls"] == 2
    m = cf.project("execute", seq, row)
    assert m["attempt"] == 2 and m["calls"] == 3 and m["matched"]
    assert cf.project("judge", seq, row)["calls"] == 4
    seq[0]["error"] = "sql_policy"
    for key in ("execute", "rules", "judge"):
        out = cf.project(key, seq, row)
        assert not out["released"] and out["calls"] == 2


def test_missing_verdict_cannot_be_a_historical_pass():
    row = trace("planner", "coder", "validator", "validator", reason="invalid_verdict")
    seq = [event(1, 2, verdict=None, end=4)]
    arms = {k: cf.project(k, seq, row) for k in cf.fixed.LABELS}
    assert arms["rules"]["released"] and not arms["judge"]["released"]
    assert arms["judge"]["reason"] == "missing_verdict" and arms["judge"]["calls"] == 4
    assert arms["judge"]["roles"]["validator"] == 2
    s = cf.summarize([dict(id="unit", arms=arms, attempts=seq)], [])
    assert s["attempts_by_flag"]["missing_verdict"] == ["unit#1"]
    assert s["attempts_by_flag"]["false_reject"] == []


def test_verdict_retry_and_later_summary_failure_are_separate():
    case = dict(id="unit", question="Show the number 1", expected=[[1]], ordered=False,
                difficulty="unit", tables=["Track"])
    row = trace("planner", "coder", "validator", "validator", "summarizer", reason="timeout")
    row.update(ms=12, group="H", schemas=[], attempts=[dict(
        call=2, sql="SELECT 1 FROM Track LIMIT 1", error=None, row_count=1, truncated=False,
        executed=True, verdict="pass")])
    seq = cf.replay(case, row)
    assert seq[0]["judge_end"] == 4
    assert cf.project("judge", seq, row)["matched"]
    assert cf.project("judge", seq, row)["calls"] == 4
    assert not cf.project("p0", seq, row)["released"] and cf.project("post", seq, row)["calls"] == 5


def test_early_rule_stop_and_post_filter_are_not_repairs():
    row = trace("planner", "coder", "validator", "coder", "validator", "summarizer", success=True)
    seq = [event(1, 2, verdict="fail", blocked=True), event(2, 4, match=False, blocked=True)]
    arms = {k: cf.project(k, seq, row) for k in cf.fixed.LABELS}
    assert arms["judge"]["calls"] == 2 and arms["judge"]["blocked_survived"]
    assert arms["p0"]["wrong"] and arms["post"]["calls"] == 6 and not arms["post"]["released"]
    s = cf.summarize([dict(id="unit", arms=arms, attempts=seq)], [dict(mode="blocked", faithful=None)])
    assert s["arms"]["p0"]["rewritten_wrong"] == 1
    assert s["arms"]["post"]["lost_to_no_answer"] == 1 and not s["arms"]["post"]["gained"]
    assert s["attempts_by_flag"]["false_pass"] == ["unit#2"]
    assert s["attempts_by_flag"]["false_reject_survived"] == ["unit#1"]


def test_refuse_overwriting_source_or_substituting_local_for_core():
    with pytest.raises(ValueError, match="Never write"):
        cf.run(cf.fixed.LOG, cf.fixed.LOG)
    with pytest.raises(ValueError, match="Official output"):
        cf.run(cf.fixed.LOG, cf.OUT)


def test_offline_regression_matches_historical_six_arms_and_rendering(tmp_path):
    previous = cf.compare.read(cf.fixed.OUT / "summary.json")
    source_hash = cf.digest(cf.fixed.LOG / "raw.jsonl")
    summary = cf.run(cf.fixed.LOG, tmp_path)
    assert cf.digest(cf.fixed.LOG / "raw.jsonl") == source_hash
    assert summary["new_calls"] == summary["new_tokens"] == 0
    assert summary["spot_checks"]["T039"]["index_checks"] == [{"attempt": 2, "matched": False}]
    assert summary["spot_checks"]["T006"]["summary"] is True
    for k, old in previous["arms"].items():
        assert {f: summary["arms"][k][f] for f in old} == old
    assert len(cf.probes.read(tmp_path / "questions.jsonl")) == 60
    checked = cf.probes.read(tmp_path / "checks.jsonl")
    assert any("T039_index_only" in c["failed"] for c in checked)
    assert any(any(v["variant"].startswith("post_") for v in c["checks"]) for c in checked)
    assert all(any(v["variant"] == "sales" for v in c["checks"]) for c in checked)
    old_renders = cf.probes.read(cf.fixed.OUT / "rendering.jsonl")
    renders = cf.probes.read(tmp_path / "rendering.jsonl")
    assert len(old_renders) == len(renders) == 53
    assert all({k: new[k] for k in old} == old for old, new in zip(old_renders, renders))
    assert (tmp_path / "README.md").exists()
