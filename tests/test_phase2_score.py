"""No generation or live traces. Test data is confined to pytest's tmp_path."""
import json
import subprocess
import sys

import pytest

from evaluation.common import cases
from phase2 import score


DEV = {c["id"]: c for c in cases("dev")}


def attempt(sql, verdict=None, **extra):
    return dict(dict(sql=sql, executed=True, truncated=False, verdict=verdict, error=None), **extra)


def row(key, *attempts, group="G", ms=100, success=True, tables=None, calls=None):
    schemas = [] if tables is None else [dict(tables=tables, bridge=[], bytes=100)]
    return dict(id=key, group=group, ms=ms, success=success, schemas=schemas, attempts=attempts,
                calls=calls or [], exit="success" if success else "stopped")


def setup_run(path, ids, rows, groups="G"):
    metadata = dict(split="dev", ids=ids, provider="offline", model="example", groups=groups)
    (path / "run.json").write_text(json.dumps(metadata), encoding="utf8")
    (path / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


def test_cli_partial_and_empty_groups(tmp_path):
    setup_run(tmp_path, ["D004", "D007", "D013"], [
        row("D004", attempt(DEV["D004"]["sql"]), group="A", tables=["Artist"]),
        row("D007", success=False, group="A"),
        row("D004", attempt("SELECT 0"), group="G", tables=[]),
    ], groups="AGH")
    subprocess.run([sys.executable, "-B", "-m", "phase2.score", str(tmp_path)], check=True)
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf8"))
    assert not metrics["complete"] and (metrics["n"], metrics["expected"]) == (3, 9)
    assert metrics["missing"]["A"] == ["D013"]
    a = metrics["groups"]["A"]
    assert a["all"]["final_rate"] == .5 and a["all"]["any_executed_rate"] == .5
    assert a["all"]["no_attempt"] == a["all"]["schema_missing"] == 1
    assert a["single"]["complete"] and a["single"]["final_rate"] == 1
    assert (a["join"]["n"], a["join"]["expected"]) == (1, 2)
    assert a["multihop"]["n"] == 0 and a["multihop"]["expected"] == 1
    assert metrics["groups"]["H"]["all"]["final_rate"] is None
    assert metrics["groups"]["G"]["all"]["final_rate"] == 0
    assert "部分进度" in (tmp_path / "summary.md").read_text(encoding="utf8")
    rows = list(map(json.loads, (tmp_path / "scores.jsonl").read_text(encoding="utf8").splitlines()))
    assert rows[0]["sql"] == DEV["D004"]["sql"]
    assert not rows[1]["first"] and not rows[1]["final"] and rows[1]["sql"] == ""


def test_repair_and_validator_denominators(tmp_path):
    rows = [
        row("D001", attempt("SELECT 0", "fail"), attempt(DEV["D001"]["sql"], "pass")),
        row("D002", attempt(DEV["D002"]["sql"], "fail"), attempt("SELECT 0", "pass")),
        row("D003", attempt(DEV["D003"]["sql"], "fail"), success=False),
        row("D004", attempt("SELECT 0", "fail"), attempt("SELECT 0", "fail"), success=False),
        row("D005", attempt(DEV["D005"]["sql"], "pass")),
        row("D006", success=False),
    ]
    setup_run(tmp_path, [r["id"] for r in rows], rows)
    r = score.score_run(tmp_path)["groups"]["G"]["all"]
    assert r["complete"] and (r["first"], r["final"]) == (3, 2)
    assert (r["retried"], r["fixed"], r["lost"], r["net"]) == (3, 1, 2, -1)
    assert r["repair_rate"] == .5 and r["recovery_rate"] == 1 / 3
    assert r["net_rate"] == -1 / 6 and r["lost_after_retry"] == 1
    assert r["wrong_passed_of_wrong"] == .25 and r["wrong_passed_of_passed"] == 1 / 3
    assert r["wrong_passed_questions"] == 1 and r["wrong_judged_questions"] == 3
    assert (r["accepted_executed"], r["last_executed"], r["false_rejects"]) == (3, 5, 2)


def test_table_macro_tokens_and_nearest_rank(tmp_path):
    rows = [
        row("D004", ms=400, tables=["Artist", "Album", "Artist"], success=False,
            calls=[dict(role="planner", input_tokens=12, output_tokens=7),
                   dict(role="coder", input_tokens=None, output_tokens=5)]),
        row("D007", ms=100, tables=["Genre"], success=False),
        row("D013", ms=200, tables=[], success=False),
        row("D006", ms=300, success=False),
    ]
    rows[1]["schemas"].append(dict(tables=["Genre", "Track"], bytes=500))
    setup_run(tmp_path, [r["id"] for r in rows], rows)
    r = score.score_run(tmp_path)["groups"]["G"]["all"]
    assert (r["mean_tables"], r["mean_schema_bytes"], r["all_tables"]) == (.75, 75, 1)
    assert r["table_precision"] == r["table_recall"] == 1.5 / 4
    assert r["table_f1"] == pytest.approx(1 / 3)
    assert r["calls"] == 2 and r["mean_calls"] == .5
    assert r["roles"] == {"planner": 1, "coder": 1}
    assert r["missing_input_tokens"] == 1 and r["known_input_tokens"] == 12
    assert r["input_tokens"] is None and r["mean_input_tokens"] is None
    assert r["output_tokens"] == 12 and r["mean_output_tokens"] == 3
    assert (r["p50_ms"], r["p95_ms"], r["p99_ms"]) == (200, 400, 400)
    assert r["wrong_passed_of_wrong"] is None and r["repair_rate"] is None


def test_replay_preserves_failed_attempts_and_ignores_unexecuted_sql():
    case = DEV["D004"]
    sql = case["sql"]
    r = score.score_one(case, row("D004", attempt(sql, executed=False), attempt(sql),
                                  attempt("SELECT no_such_column", "fail"), success=False))
    assert not r["first_executed"] and not r["first"] and r["any_executed"]
    assert not r["final"] and r["sql"] == ""
    assert r["outcomes"][-1]["replay_error"] == "sql_execution"
    r = score.score_one(case, row("D004", attempt(sql, "pass", truncated=True)))
    assert not r["final"] and r["outcomes"][0]["truncation_changed"]
    assert r["wrong_passed"] == 1
    r = score.score_one(case, row("D004", attempt(sql), attempt(sql, executed=False)))
    assert r["first_executed"] and r["any_executed"] and not r["last_executed"]
    assert not r["final"]


@pytest.mark.parametrize("ids,rows", [
    (["D004", "D004"], []),
    (["D004"], [row("D004"), row("D004")]),
    (["D004"], [row("D005")]),
    (["D004"], [row("D004", group="A")]),
    (["T001"], []),
])
def test_reject_mixed_or_duplicate_data(tmp_path, ids, rows):
    setup_run(tmp_path, ids, rows)
    with pytest.raises(ValueError):
        score.score_run(tmp_path)
    assert not (tmp_path / "metrics.json").exists()
