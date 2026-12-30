"""Post-hoc checks of actual matching SQL on independent targeted counterexamples.

All writes are to temporary project-local SQLite copies. Only the standard
read-only SQL executor receives a model output. Never run it as a script.
"""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from backend.sql.sql_executor import execute_sql
from evaluation.common import DB_HASH, OUT, ROOT, cases, matches, save
from evaluation.data.build import DB, require
from evaluation.data.counterexamples import mutate

CHANGES = {
    "T019": ("Change only invoice 177's billing country. The customer's address is unchanged.",
             "UPDATE Invoice SET BillingCountry='Canada' WHERE InvoiceId=177"),
    "T032": ("Increase the file size of a track purchased in the USA in 2025.",
             "UPDATE Track SET Bytes=700000000 WHERE TrackId=726"),
    "T041": ("Give Metallica one Rock track. Black Sabbath still only has Metal.",
             "UPDATE Track SET GenreId=1 WHERE TrackId=408"),
    "T056": ("Reclassify customer 16's Jazz purchases to a different genre, leaving Rock.",
             """UPDATE Track SET GenreId=(SELECT GenreId FROM Genre WHERE Name='Opera')
                WHERE GenreId=(SELECT GenreId FROM Genre WHERE Name='Jazz')
                AND TrackId IN (SELECT l.TrackId FROM InvoiceLine l JOIN Invoice i
                ON l.InvoiceId=i.InvoiceId WHERE i.CustomerId=16)"""),
}

EXTRA = [
    ("T011", "A customer with a phone but no fax no longer has a support representative.",
     "UPDATE Customer SET SupportRepId=NULL WHERE CustomerId=2"),
    ("T019", "Change the quantity on one Brazilian invoice line and adjust the invoice total.", None),
    ("T032", "Move the invoice holding the largest file to noon on the last day of 2024.",
     "UPDATE Invoice SET InvoiceDate='2024-12-31 12:00:00' WHERE InvoiceId=311"),
    ("T048", "Move invoice 144 to noon on the last day of 2022.",
     "UPDATE Invoice SET InvoiceDate='2022-12-31 12:00:00' WHERE InvoiceId=144"),
]


def run():
    data = {c["id"]: c for c in cases()}
    files = ["generation_test", "generation_test_llama3", "agent_test", "agent_test_llama3"]
    predictions = {}
    for stem in files:
        path = OUT / (stem + ".jsonl")
        rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        require([r["id"] for r in rows] == list(data), "Incomplete run: " + stem)
        groups = ["base", "bfs"] if stem.startswith("generation") else ["agent"]
        for group in groups:
            predictions[stem + "/" + group] = {r["id"]: r.get(group, r) for r in rows}
    details = []
    for name, by_id in predictions.items():
        for uid, record in by_id.items():
            if record["correct"]:
                require(matches(data[uid], execute_sql(record["sql"], DB)), (name, uid, "no replay"))
    tmp = ROOT.parent / ".runtime"
    tmp.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as source:
        for uid, purpose, change in [(k, *v) for k, v in CHANGES.items()] + EXTRA:
            with TemporaryDirectory(dir=tmp) as work:
                copy = Path(work) / "snapshot.db"
                with closing(sqlite3.connect(copy)) as conn:
                    source.backup(conn)
                    conn.execute("PRAGMA foreign_keys=ON")
                    with conn:
                        if change:
                            modified = conn.execute(change).rowcount
                        else:
                            mutate(conn, uid)
                            modified = conn.total_changes
                    require(modified > 0 and not conn.execute("PRAGMA foreign_key_check").fetchall(), uid)
                gold = execute_sql(data[uid]["sql"], copy)
                require(gold["success"] and not gold["truncated"], uid)
                expected = {**data[uid], "expected": gold["rows"]}
                for name, by_id in predictions.items():
                    row = by_id[uid]
                    if not row["correct"]:
                        continue
                    actual = execute_sql(row["sql"], copy)
                    require(actual["success"] and not actual["truncated"], (uid, name, "execution"))
                    details.append(dict(id=uid, variant=name, change=purpose, modified=modified,
                                        original_gold=data[uid]["expected"], new_gold=gold["rows"],
                                        actual=actual["rows"], still_matches=matches(expected, actual)))
    require(hashlib.sha256(DB.read_bytes()).hexdigest() == DB_HASH, "original database changed")
    summary = {}
    for name, by_id in predictions.items():
        tested = [d for d in details if d["variant"] == name]
        summary[name] = dict(snapshot_matches=sum(r["correct"] for r in by_id.values()),
                             targeted_cases=len(tested),
                             disproved=sorted({d["id"] for d in tested if not d["still_matches"]}))
    save("audit_matches.json", dict(
        scope="Eight post hoc targeted stress tests after inspecting Llama 3 8B predictions. "
              "A difference disproves equivalence. Remaining matches are not verified correct.",
        summary=summary, details=details))
    print(summary)


if __name__ == "__main__":
    run()

