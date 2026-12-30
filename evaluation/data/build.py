"""Rebuild or verify the frozen question set against the local, read-only Chinook DB."""
import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

if __package__:
    from .semantic_checks import check_answers
else:
    from semantic_checks import check_answers

HERE = Path(__file__).resolve().parent
DB = HERE.parents[1] / "data" / "chinook.db"
SNAPSHOT = "7651ba378ac2fcd0dfc3c66fb101f7a7eed3ba39a612ec642b96e20702061f15"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def collect(db):
    fks = []
    for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'"):
        for _, _, parent, child_key, parent_key, *_ in db.execute(f'PRAGMA foreign_key_list("{table}")'):
            if parent != table:  # no self-joins in this edition
                fks.append((table, parent, child_key, parent_key))
    reads = set()

    def record(action, table, column, _schema, _source):
        if action == sqlite3.SQLITE_READ and column:
            reads.add((table, column))
        return sqlite3.SQLITE_OK

    db.set_authorizer(record)
    cases = []
    shapes = set()
    questions = set()
    for entry in (HERE / "questions.sql").read_text(encoding="utf-8").strip().split("-- "):
        if not entry.strip():
            continue
        heading, raw = entry.split("\n", 1)
        uid, question = heading.split(" ", 1)
        sql = " ".join(raw.strip().removesuffix(";").split())
        shape = re.sub(r"'[^']*'|\b\d+(?:\.\d+)?\b", "?", sql.lower())
        require(shape not in shapes and question.lower() not in questions, (uid, "duplicate"))
        shapes.add(shape)
        questions.add(question.lower())
        require(sql.startswith("SELECT "), uid)
        reads.clear()
        expected = [list(row) for row in db.execute(sql)]
        ordered = "ORDER BY" in sql
        require(1 <= len(expected) <= 5 and all(None not in row for row in expected), (uid, expected))
        require(ordered or ("LIMIT" not in sql and len(expected) == 1), (uid, "order"))
        tables = sorted({table for table, _ in reads})
        columns = sorted(f"{table}.{col}" for table, col in reads)
        edges = []
        for child, parent, left, right in sorted(fks):
            if child in tables and parent in tables:
                require((child, left) in reads and (parent, right) in reads, (uid, child, parent))
                edges.append([child, parent])
        # Chinook without Employee.ReportsTo is a tree. Verify every inferred
        # edge corresponds to an explicit equality in these specific SELECTs.
        aliases = dict((alias, table) for table, alias in re.findall(r"(?:FROM|JOIN) (\w+) ([a-z])\b", sql))
        linked = {frozenset(((aliases[a], x), (aliases[b], y)))
                  for a, x, b, y in re.findall(r"\b([a-z])\.(\w+) = ([a-z])\.(\w+)\b", sql)}
        for child, parent, left, right in fks:
            if [child, parent] in edges:
                require(frozenset(((child, left), (parent, right))) in linked, (uid, "join"))
        require(len(edges) == len(tables) - 1, (uid, "disconnected"))
        count = len(tables)
        cases.append(dict(id=uid, split="dev" if uid.startswith("D") else "test", question=question,
                          sql=sql, tables=tables, columns=columns, ordered=ordered,
                          difficulty={1: "easy", 2: "medium"}.get(count, "hard"),
                          expected=expected, edges=edges))
    # With Python 3.10, passing None here would deny subsequent statements.
    db.set_authorizer(lambda *_: sqlite3.SQLITE_OK)
    ids = [f"{p}{n:03d}" for p, k in (("D", 24), ("T", 60)) for n in range(1, k + 1)]
    require([item["id"] for item in cases] == ids, "case ids")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate cases.jsonl instead of checking")
    args = parser.parse_args()
    require(hashlib.sha256(DB.read_bytes()).hexdigest() == SNAPSHOT, "unexpected database snapshot")
    ambiguous = [json.loads(line) for line in (HERE / "ambiguous.jsonl").read_text(encoding="utf-8").splitlines()]
    require([r["id"] for r in ambiguous] == [f"A{i:03d}" for i in range(1, 9)], "clarification ids")
    require(all(r["expected_action"] == "clarify" and r["ambiguity"] and r["example_clarification"]
                and "sql" not in r for r in ambiguous), "clarification labels")
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True, cached_statements=0)) as db:
        db.execute("PRAGMA query_only=ON")
        require(not db.execute("PRAGMA foreign_key_check").fetchall(), "orphaned FK")
        cases = collect(db)
        require(len({c["question"].casefold() for c in cases + ambiguous}) == 92, "repeated question")
        checked = check_answers(db, cases)
        db.execute("PRAGMA reverse_unordered_selects=ON")
        for item in cases:
            rows = [list(row) for row in db.execute(item["sql"])]
            require(rows == item["expected"], (item["id"], "order or rounding"))
    target = HERE / "cases.jsonl"
    output = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in cases)
    if args.write:
        target.write_bytes(output.encode("utf-8"))
    require(target.read_text(encoding="utf-8") == output, "reference JSONL drift")
    print("Verified", len(cases), "cases using SQLite", sqlite3.sqlite_version)
    print("Independently calculated", len(checked), "answers", " ".join(checked))
    print("Clarification schema checks", len(ambiguous))
    print("Table counts", sorted(Counter((r["split"], len(r["tables"])) for r in cases).items()))
    print("SHA256", hashlib.sha256(output.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    main()
