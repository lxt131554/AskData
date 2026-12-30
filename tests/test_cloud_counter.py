"""Offline only. Read the archived local run and write generated files in a temporary directory."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import pytest

from experiments import cloud_counter as audit


def test_status_priority_and_multiset_preserve_duplicates():
    assert audit.status(False, {}) == "not_matched"
    assert audit.status(True, {}) == "untested"
    assert audit.status(True, {"sales": True, "catalog": None}) == "untested"
    assert audit.status(True, {"sales": False, "catalog": None}) == "disproved"
    assert audit.status(True, {"sales": True}) == "survived"
    a = [[1], [2], [2]]
    assert audit.equality(a, [[2], [1], [2]]) == {"ordered_equal": False, "multiset_equal": True}
    assert not audit.equality(a, [[2], [1], [1]])["multiset_equal"]
    assert audit.equality([[0.3]], [[0.1 + 0.2]])["ordered_equal"]


def test_candidate_rejects_writes_and_never_credits_truncated_data():
    case = {"id": "T001", "ordered": False}
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE items(id INTEGER)")
        rejected = audit.candidate(db, dict(sql="DELETE FROM items", truncated=False), case, [], set())
        assert rejected["matched"] is None and rejected["error"]
        clipped = audit.candidate(db, dict(sql="SELECT 1", truncated=True), case, [[1]], set())
        assert clipped["matched"] is None
        recovered = audit.candidate(db, dict(sql="SELECT 1", truncated=False), case, [[1]], set())
        assert recovered["matched"] is True
        assert db.execute("SELECT 1").fetchall() == [(1,)]


def test_missing_probes_never_survive_and_misaligned_data_fails():
    k = ("T028", "A")
    case = {k[0]: {"ordered": True}}
    expected = {k: (True, "SELECT 1")}
    probe = dict(variant="sales", actual=[[1]], expected=[[1]], matched=True, error=None, truncated=False)
    row = dict(id=k[0], group=k[1], final=True, sql="SELECT 1", checks=[probe])
    values = audit.checks(case, [row], [], expected)[k]
    assert values["sales"] and values["reverse"] is None and values["post_T028"] is None
    assert audit.status(True, values) == "untested"
    with pytest.raises(ValueError, match="duplicate"):
        audit.checks(case, [row, row], [], expected)
    with pytest.raises(ValueError, match="stale"):
        audit.checks(case, [dict(row, sql="SELECT 2")], [], expected)
    with pytest.raises(ValueError, match="inconsistent"):
        audit.checks(case, [dict(row, checks=[dict(probe, actual=[[2]])])], [], expected)
    with pytest.raises(ValueError, match="incomplete"):
        audit.checks(case, [], [], expected)


def test_gains_require_reexecution_and_loss_to_rejection_is_distinct():
    valid = {"original": dict(matched=True)}
    item = dict(archived_match=True, engines={audit.PRIMARY: valid, audit.SECONDARY: valid})
    row = dict(id="T010", keys=["1", "2"], first_match=False, final_match=True,
               first_checks={}, final_checks={"sales": True}, first_error="sql_execution", accepted=True)
    audit.annotate(row, {"2": item})
    assert row["regenerated_executed"] and row["checked_reason"] == "after_sql_execution"
    row.update(first_match=True, first_checks={"sales": None}, first_error=None)
    audit.annotate(row, {"1": item, "2": item})
    assert row["checked_reason"] == "unconfirmed_gain"
    row.update(first_checks={"sales": True}, final_match=False, final_checks={}, accepted=False)
    audit.annotate(row, {"1": item})
    assert row["raw_change"] == "loss" and row["checked_reason"] == "no_delivery"
    assert not row["regenerated_executed"]
    row.update(keys=[], first_match=False, first_checks={})
    audit.annotate(row, {})
    assert row["raw_change"] == row["checked_change"] == "neither"


@pytest.mark.skipif(sqlite3.sqlite_version != audit.PRIMARY or not audit.SECOND_PYTHON.is_file(),
                    reason="the two pinned SQLite runtimes are required")
def test_dual_engine_review_of_immutable_archive():
    source = audit.ROOT / "phase2/runs/local8"
    tmp = audit.ROOT / ".runtime"
    tmp.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=tmp, prefix="cloud-counter-test-") as directory:
        out = Path(directory)
        report = audit.review([(source, "ABCDEFGHO")], audit.SECOND_PYTHON, out)
        assert report == audit.read_json(out / "summary.json")
        assert report["questions"] == 540 and report["executed"] == 430
        assert len(audit.jsonl(out / "questions.jsonl")) == 540
        assert "3.55.0" in (out / "README.md").read_text(encoding="utf8")
        for file in ("raw.jsonl", "scores.jsonl"):
            assert report["inputs"]["local8"]["sha256"][file] == audit.HASH["phase2/runs/local8/" + file]
        diff = report["differences"]
        assert not diff["primary_drift"] and not diff["failed"]
        assert set(diff["score"]) == {f"T014/{g}/1" for g in "ABCDE"}
        assert set(diff["variant"]) == {f"T028/{g}/1" for g in "FGH"}
        groups = report["groups"]
        assert len(groups["A"]["final"]["matched"]) == 18
        assert len(groups["A"]["final"]["secondary_matched"]) == 19
        assert {g for g, row in groups.items() if row["final"]["index_added"]} == set("ABCDEGH")
        h = groups["H"]
        assert h["raw_reason"]["after_sql_execution"] == ["T032", "T039"]
        assert h["raw_reason"]["no_delivery"] == ["T041"]
        assert h["first"]["survived"] == h["final"]["survived"]
        assert len(h["final"]["survived"]) == 9
        assert len(h["final"]["disproved"]) == 6
        assert h["checked_change"]["gain"] == h["checked_change"]["loss"] == []
        rows = {x["key"]: x for x in audit.jsonl(out / "attempts.jsonl")}
        assert len(rows) == 430
        controls = audit.read_json(out / "fixtures.json")
        for version in (audit.PRIMARY, audit.SECONDARY):
            case = rows["T039/H/2"]["engines"][version]
            assert case["access_change"] == dict(ordered_equal=False, multiset_equal=True)
            assert case["original"]["matched"] and not case["variant"]["matched"]
            assert case["variant"]["plan"] and case["original"]["plan"]
            assert controls[version]["T028"]["variant"]["oracle"]["top"][:2] == [["Latin", 82665], ["Rock", 82665]]
            assert controls[version]["T014"]["variant"]["oracle"]["ranked"][1:4] == [[i, 3960] for i in range(31, 34)]
        assert audit.digest((audit.ROOT / audit.DB).read_bytes()) == audit.HASH[audit.DB]
