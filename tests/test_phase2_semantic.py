"""Offline only. Neither model calls nor writes to the source DB are required."""
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import pytest

from phase2 import semantic
from evaluation.common import cases
from evaluation.data.counterexamples import mistakes


def run_spec(ids, split="test", groups="A"):
    return dict(ids=ids, split=split, groups=groups, provider="selftest", model="reference")


def accepted(uid, sql, group="A"):
    return dict(id=uid, group=group, final=True, sql=sql)


@pytest.mark.parametrize("split", ["dev", "test"])
def test_reference_controls_and_source_integrity(split):
    data = cases(split)
    spec = run_spec([c["id"] for c in data], split)
    rows = semantic.audit(spec, [accepted(c["id"], c["sql"]) for c in data])
    assert len(rows) == len(data)
    assert semantic.digest(semantic.DB) == semantic.DB_HASH
    assert semantic.sql_executor.sqlite3 is sqlite3
    assert all(row["status"] == "survived" for row in rows)
    for case, row in zip(data, rows):
        variants = {c["variant"] for c in row["checks"]}
        assert {"sales", "catalog"} <= variants
        assert ("reverse" in variants) == case["ordered"]
    if split == "test":
        used = {c["variant"] for row in rows for c in row["checks"]}
        assert used == {name for name, _, _ in semantic.VARIANTS} | {"reverse"}


def test_mutants_match_original_but_fail_counterexamples():
    data = {c["id"]: c for c in cases()}
    rows = [accepted(uid, sql) for uid, _, sql in mistakes(data) if uid != "T013"]
    rows.append(accepted("T013", data["T013"]["sql"].split(" ORDER BY")[0]))
    rows.append(accepted("T026", data["T026"]["sql"].replace("SELECT DISTINCT", "SELECT")))
    spec = run_spec([r["id"] for r in rows])
    checked = {r["id"]: r for r in semantic.audit(spec, rows)}
    assert all(r["status"] == "disproved" for r in checked.values())
    assert "reverse" in checked["T013"]["failed"]
    assert "catalog" in checked["T026"]["failed"]
    assert "extra_T019" in checked["T019"]["failed"]
    for uid in ("T028", "T030", "T038"):
        assert "mutate_" + uid in checked[uid]["failed"]


def test_incomplete_not_success_and_disproof_takes_priority():
    row = dict(final=True, checks=[dict(variant="first", matched=None)])
    assert semantic.classify(row) == "untested"
    assert row["incomplete"] == ["first"]
    row["checks"].append(dict(variant="second", matched=False))
    assert semantic.classify(row) == "disproved"


def test_bad_input_and_replay_refused():
    spec = run_spec(["T001"])
    rejected = dict(id="T001", group="A", final=False)
    with pytest.raises(ValueError, match="duplicate score"):
        semantic.audit(spec, [rejected, rejected])
    with pytest.raises(ValueError, match="outside run"):
        semantic.audit(spec, [dict(rejected, group="H")])
    with pytest.raises(ValueError, match="cannot replay"):
        semantic.audit(spec, [accepted("T001", "SELECT 1")])
    with pytest.raises(ValueError, match="cannot replay"):
        semantic.audit(spec, [accepted("T001", "UPDATE Album SET Title = Title")])
    assert semantic.digest(semantic.DB) == semantic.DB_HASH


def test_partial_run_report_and_no_sql_for_failed_cases():
    root = semantic.ROOT.parent / ".runtime"
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        config = run_spec(["T001", "T002"], groups="AH")
        rows = [accepted("T001", cases()[0]["sql"]), dict(id="T002", group="A", final=False)]
        (folder / "run.json").write_text(json.dumps(config), encoding="utf8")
        (folder / "scores.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
        semantic.main(folder)
        result = (folder / "semantic.jsonl").read_text(encoding="utf8")
        checked = list(map(json.loads, result.splitlines()))
        assert [r["status"] for r in checked] == ["survived", "not_matched"]
        assert not checked[1]["checks"]
        report = (folder / "semantic.md").read_text(encoding="utf8")
        assert "|A|2/2|1|0|1|0|50.00%|50.00%|" in report
        assert "|H|0/2|0|0|0|0|—|—|" in report
        assert "独立语义正确率仍未知" in report
