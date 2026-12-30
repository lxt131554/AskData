"""Run the offline checks from the repository root with python -B -m evaluation.verify.

Only evaluation/results is written. No retrieval, model, or external HTTP endpoint
is required. The production SQL executor receives reference SQL, never questions.
"""
import hashlib
import json
import platform
import sqlite3
from collections import Counter
from contextlib import closing

from backend.sql.sql_executor import MAX_BYTES, MAX_ROWS, TIMEOUT_SECONDS, execute_sql
from evaluation import faults, load, repair_checks, sql_checks
from evaluation.common import DB_HASH, cases, matches, save
from evaluation.data import build, counterexamples
from evaluation.data.build import DB, HERE, require


def coverage(rows):
    return {
        "questions": len(rows),
        "table_counts": dict(sorted(Counter(len(r["tables"]) for r in rows).items())),
        "tables": len({t for r in rows for t in r["tables"]}),
        "columns": len({c for r in rows for c in r["columns"]}),
        "cross_table_edges": len({tuple(e) for r in rows for e in r["edges"]}),
        "ordered": sum(r["ordered"] for r in rows),
    }


def dataset(rows):
    """Reuse the builder's SQL and label checks without exposing its --write mode."""
    ambiguous = [json.loads(line) for line in
                 (HERE / "ambiguous.jsonl").read_text(encoding="utf-8").splitlines()]
    require([r["id"] for r in ambiguous] == [f"A{i:03d}" for i in range(1, 9)], "clarification ids")
    require(all(r["expected_action"] == "clarify" and r["ambiguity"] and r["example_clarification"]
                and "sql" not in r for r in ambiguous), "clarification labels")
    require(len({r["question"].casefold() for r in rows + ambiguous}) == len(rows) + len(ambiguous),
            "duplicate questions")
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True, cached_statements=0)) as db:
        db.execute("PRAGMA query_only=ON")
        require(not db.execute("PRAGMA foreign_key_check").fetchall(), "orphaned foreign key")
        rebuilt = build.collect(db)
        require(rebuilt == rows, "reference SQL, labels or results changed")
        independent = build.check_answers(db, rows)
        db.execute("PRAGMA reverse_unordered_selects=ON")
        for r in rows:
            require([list(row) for row in db.execute(r["sql"])] == r["expected"],
                    (r["id"], "order or rounding"))
    return {
        "scope": "Reference reproducibility on one SQLite snapshot. No model or clarification scoring.",
        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
        "db_sha256": DB_HASH,
        "data_sha256": hashlib.sha256((HERE / "cases.jsonl").read_bytes()).hexdigest(),
        "all": coverage(rows),
        "splits": {s: coverage([r for r in rows if r["split"] == s]) for s in ("dev", "test")},
        "rebuilt_and_reverse_checked": len(rows),
        "independently_recomputed": independent,
        "clarification_labels_checked": len(ambiguous),
    }


def executor(rows):
    # Pin the demo permissions and limits so deployment settings cannot change the experiment.
    policy = dict(allowlist={t: ["*"] for t in sorted({t for r in rows for t in r["tables"]})},
                  max_rows=MAX_ROWS, max_bytes=MAX_BYTES, timeout_seconds=TIMEOUT_SECONDS)
    details = []
    for row in rows:
        result = execute_sql(row["sql"], DB, **policy)
        details.append({
            "id": row["id"], "split": row["split"], "executed": result["success"],
            "matched": matches(row, result), "row_count": result["row_count"],
            "truncated": result["truncated"], "error_code": result["error_code"],
        })

    def summary(subset):
        return {"n": len(subset), "executed": sum(r["executed"] for r in subset),
                "matched": sum(r["matched"] for r in subset)}

    return {
        "scope": "Executor compatibility with gold SQL, not model accuracy or semantic correctness.",
        "comparison": "Six decimal places. Ordered rows when requested, otherwise a multiset. "
                      "Truncated results fail.",
        "db_sha256": DB_HASH, "policy": policy, "all": summary(details),
        "splits": {s: summary([r for r in details if r["split"] == s]) for s in ("dev", "test")},
        "details": details,
    }


def main():
    rows = cases("dev") + cases("test")
    data = dataset(rows)
    save("dataset.json", data)
    print("dataset", data["all"], "independent", len(data["independently_recomputed"]),
          "clarification labels", data["clarification_labels_checked"])

    mutations = counterexamples.run()
    frozen = json.loads((HERE / "counterexamples.json").read_text(encoding="utf-8"))
    require(mutations["details"] == frozen["details"], "counterexample results changed")
    save("counterexamples.json", mutations)
    print("counterexamples", mutations["detected_original"], "->", mutations["detected_with_fixtures"],
          "of", mutations["mutants"])

    report = executor(rows)
    save("executor.json", report)
    print("executor", report["splits"])
    for suite in (faults, load, sql_checks, repair_checks):
        name = suite.__name__.split(".")[-1]
        save(name + ".json", suite.run())
        print("saved", name + ".json")
    require(hashlib.sha256(DB.read_bytes()).hexdigest() == DB_HASH, "source database changed")
    require(report["all"]["matched"] == len(rows), "gold SQL mismatch, inspect executor.json")


if __name__ == "__main__":
    main()
