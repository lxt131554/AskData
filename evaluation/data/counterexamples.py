"""Run targeted SQL mutation tests in memory. The source DB is always opened read-only."""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing

from .build import DB, HERE, SNAPSHOT, require

# Data changes apply independently. A paired invoice correction keeps totals
# consistent for the quantity and price mutations.
ADJUST_INVOICE = """UPDATE Invoice SET Total = (
    SELECT ROUND(SUM(l.Quantity * l.UnitPrice), 2) FROM InvoiceLine l
    WHERE l.InvoiceId = Invoice.InvoiceId
) WHERE InvoiceId = (SELECT InvoiceId FROM InvoiceLine WHERE InvoiceLineId = ?)"""


def mutate(db, uid):
    if uid == "T019":
        key, = db.execute("""SELECT MIN(l.InvoiceLineId) FROM InvoiceLine l
            JOIN Invoice i ON i.InvoiceId = l.InvoiceId WHERE i.BillingCountry = 'Brazil'
            AND i.InvoiceDate >= '2023-01-01' AND i.InvoiceDate < '2023-07-01'""").fetchone()
        db.execute("UPDATE InvoiceLine SET Quantity = 3 WHERE InvoiceLineId = ?", (key,))
        db.execute(ADJUST_INVOICE, (key,))
        return {"InvoiceLineId": key, "Quantity": 3, "recompute_invoice": True}
    if uid == "T028":
        key, = db.execute("""SELECT MIN(l.InvoiceLineId) FROM InvoiceLine l JOIN Track t
            ON t.TrackId = l.TrackId JOIN Genre g ON g.GenreId = t.GenreId WHERE g.Name = 'Rock'""").fetchone()
        db.execute("UPDATE InvoiceLine SET UnitPrice = 0.49 WHERE InvoiceLineId = ?", (key,))
        db.execute(ADJUST_INVOICE, (key,))
        return {"InvoiceLineId": key, "UnitPrice": 0.49, "recompute_invoice": True}
    if uid == "T038":
        key, = db.execute("""SELECT MIN(i.InvoiceId) FROM Invoice i
            JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId JOIN Track t ON t.TrackId = l.TrackId
            JOIN Genre g ON g.GenreId = t.GenreId WHERE g.Name = 'Jazz' AND i.BillingCountry = 'USA'""").fetchone()
        db.execute("UPDATE Invoice SET BillingCountry = 'Canada' WHERE InvoiceId = ?", (key,))
        return {"InvoiceId": key, "BillingCountry": "Canada"}
    if uid == "T030":
        # A second purchase of the same track by the same customer, on another invoice.
        invoice, = db.execute("""SELECT MIN(InvoiceId) FROM Invoice WHERE CustomerId =
            (SELECT CustomerId FROM Invoice WHERE InvoiceId = 1) AND InvoiceId <> 1""").fetchone()
        db.execute("""INSERT INTO InvoiceLine (InvoiceLineId, InvoiceId, TrackId, UnitPrice, Quantity)
            SELECT 10000, ?, TrackId, UnitPrice, 1 FROM InvoiceLine WHERE InvoiceLineId = 1""", (invoice,))
        db.execute(ADJUST_INVOICE, (10000,))
        return {"copy_of_line": 1, "InvoiceId": invoice, "InvoiceLineId": 10000, "recompute_invoice": True}
    if uid == "T013":
        return {"control": "No change. Movies and Audiobooks already have duplicate names."}
    raise ValueError(uid)


def mistakes(ref):
    def substitute(uid, old, new):
        sql = ref[uid]["sql"]
        require(sql.count(old) == 1, (uid, "SQL changed"))
        return sql.replace(old, new)

    yield "T019", "count_lines_as_units", substitute("T019", "SUM(l.Quantity)", "COUNT(*)")
    yield "T028", "use_list_price", substitute("T028", "l.UnitPrice", "t.UnitPrice")
    yield "T038", "use_customer_country", (
        "SELECT c.Country, SUM(l.Quantity) AS units FROM Invoice i "
        "JOIN Customer c ON c.CustomerId = i.CustomerId JOIN InvoiceLine l ON l.InvoiceId = i.InvoiceId "
        "JOIN Track t ON t.TrackId = l.TrackId JOIN Genre g ON g.GenreId = t.GenreId "
        "WHERE g.Name = 'Jazz' GROUP BY c.Country ORDER BY units DESC, c.Country LIMIT 4"
    )
    yield "T030", "forget_distinct", substitute("T030", "COUNT(DISTINCT l.TrackId)", "COUNT(l.TrackId)")
    yield "T013", "merge_empty_playlists_by_name", (
        "SELECT MIN(p.PlaylistId), p.Name FROM Playlist p LEFT JOIN PlaylistTrack x "
        "ON x.PlaylistId = p.PlaylistId WHERE x.TrackId IS NULL GROUP BY p.Name ORDER BY MIN(p.PlaylistId)"
    )


def compare(db, reference, mutant):
    good = [list(row) for row in db.execute(reference)]
    bad = [list(row) for row in db.execute(mutant)]
    return {"reference_rows": good, "mutant_rows": bad, "detected": good != bad}


def run():
    require(hashlib.sha256(DB.read_bytes()).hexdigest() == SNAPSHOT, "database changed")
    data = (HERE / "cases.jsonl").read_bytes()
    ref = {r["id"]: r for r in map(json.loads, data.splitlines())}
    detail = []
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as source:
        source.execute("PRAGMA query_only = ON")
        for uid, kind, bad in mistakes(ref):
            sql = ref[uid]["sql"]
            baseline = compare(source, sql, bad)
            require(baseline["reference_rows"] == ref[uid]["expected"], (uid, "wrong baseline"))
            with closing(sqlite3.connect(":memory:")) as db:
                source.backup(db)
                db.execute("PRAGMA foreign_keys=ON")
                with db:
                    change = mutate(db, uid)
                db.execute("PRAGMA query_only=ON")
                require(not db.execute("PRAGMA foreign_key_check").fetchall(), uid)
                changed = compare(db, sql, bad)
            require(baseline["detected"] == (uid == "T013") and changed["detected"], (uid, "unexpected result"))
            detail.append({"id": uid, "split": ref[uid]["split"], "mistake": kind, "reference_sql": sql,
                           "mutant_sql": bad, "original": baseline, "change": change, "counterfactual": changed})
    require(hashlib.sha256(DB.read_bytes()).hexdigest() == SNAPSHOT, "source changed")
    return {
        "scope": "Targeted regression fixtures, including one unchanged positive control. No model calls.",
        "comparison": "Ordered row values on the original snapshot vs original plus one targeted fixture per mutant.",
        "limitations": "Chosen counterexamples, not an unbiased estimate of natural SQL correctness.",
        "database_sha256": SNAPSHOT, "data_sha256": hashlib.sha256(data).hexdigest(),
        "sqlite_version": sqlite3.sqlite_version, "mutants": len(detail),
        "detected_original": sum(row["original"]["detected"] for row in detail),
        "detected_with_fixtures": sum(row["original"]["detected"] or row["counterfactual"]["detected"]
                                      for row in detail),
        "details": detail,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="also save counterexamples.json")
    args = parser.parse_args()
    output = json.dumps(run(), indent=2, ensure_ascii=True, allow_nan=False)
    if args.write:
        (HERE / "counterexamples.json").write_bytes((output + "\n").encode("utf-8"))
    print(output)
