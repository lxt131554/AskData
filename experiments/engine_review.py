"""Offline review of immutable P0 outputs. Run from P1, no model or network.

  python -B experiments/engine_review.py --second-python <other-python.exe>
Use the Python 3.10 / SQLite 3.40.1 environment as the primary interpreter.
The two interpreters need the standard library only. Point --frozen at an
extracted copy of the P0 review ZIP, or the unchanged P0 evidence inside P1.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import runpy
import sqlite3
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ATTACHMENT = ROOT / "review_inputs/AskData_P0_replay.py"
ATTACHMENT_HASH = "45f36dbda6bedfff84cb477a04a0b21f8e231c1abcdec0642669f7e0e344858c"
PAIRED_HASH = "8e53bf053a247f0c4bebbf2db6e461b80be811ab4d55805b6960de080c84ae81"
GROUPS = "ABCDEFGHO"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())


def read_json(path):
    return json.loads(path.read_bytes())


@contextmanager
def fixture(source, operations=()):
    """Only update an in-memory backup. Make all replay reads query-only."""
    with closing(sqlite3.connect(":memory:")) as db:
        source.backup(db)
        db.execute("PRAGMA trusted_schema=OFF")
        for sql in operations:
            db.execute(sql)
        db.commit()
        db.execute("PRAGMA query_only=ON")
        require(not db.execute("PRAGMA foreign_key_check").fetchall(), "Broken fixture FK")
        yield db


def money(amount):
    # All unit prices and all invoice totals in these fixtures are exact cents.
    # Reject additional precision rather than inventing a before-vs-after rule.
    d = Decimal(str(amount))
    require(d == d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), "Sub-cent amount")
    return int(d * 100)


def cents(db, variant):
    """Independent base-table summation, no generated or reference SQL involved."""
    by_id = {}
    total = defaultdict(int)
    if variant == "T014":
        for cid, first, last, country in db.execute("SELECT CustomerId,FirstName,LastName,Country FROM Customer"):
            if country == "Canada":
                by_id[cid] = (first, last)
        for cid, amount in db.execute("SELECT CustomerId,Total FROM Invoice"):
            if cid in by_id:
                total[cid] += money(amount)
        ranked = sorted(total.items(), key=lambda row: (-row[1], row[0]))
        return dict(unit="cent", keys=["-cents", "+CustomerId"], ranked=ranked,
                    top=[[first, last, value] for cid, value in ranked[:5] for first, last in [by_id[cid]]])
    names = dict(db.execute("SELECT GenreId,Name FROM Genre"))
    genre = dict(db.execute("SELECT TrackId,GenreId FROM Track"))
    invoices = defaultdict(int)
    for tid, qty, price, bill in db.execute("SELECT TrackId,Quantity,UnitPrice,InvoiceId FROM InvoiceLine"):
        value = qty * money(price)
        total[names[genre[tid]]] += value
        invoices[bill] += value
    require(all(money(value) == invoices[bill] for bill, value in db.execute("SELECT InvoiceId,Total FROM Invoice")),
            "Invoice mismatch")
    ranked = sorted(total.items(), key=lambda row: (-row[1], row[0]))
    return dict(unit="cent", keys=["-cents", "+Name"], ranked=ranked,
                top=[[name, value] for name, value in ranked[:3]])


def money_case(db, uid, sql, raw, groups, norm, case):
    reference = db.execute(sql).fetchall()
    oracle = cents(db, uid)
    require([list(row[:-1]) + [money(row[-1])] for row in reference] == oracle["top"], uid + " Oracle mismatch")
    by_group = {}
    for g in groups:
        statement = raw[uid, g]["attempts"][-1]["sql"]
        rows = db.execute(statement).fetchall()
        by_group[g] = dict(sql=statement, rows=rows, matches=norm(rows, case) == norm(reference, case))
    return dict(reference=reference, oracle=oracle, by_group=by_group)


def query_plan(db, statement):
    return db.execute("EXPLAIN QUERY PLAN " + statement).fetchall()


def attempts(db, helper, raw, scores, cases, line_no):
    """Supply a row-level audit trail for the external reviewer's group totals."""
    traces = []
    for (uid, g), record in raw.items():
        case = cases[uid]
        for n, step in enumerate(record["attempts"], 1):
            if not step["executed"]:
                continue
            result = helper["query"](db, step["sql"])
            norm = helper["norm"]
            correct = not step["truncated"] and norm(result, case) == norm(case["expected"], case)
            comparison = norm(result, case)
            normalized = comparison if case["ordered"] else sorted(comparison.items(), key=repr)
            traces.append(dict(id=uid, group=g, attempt=n, line=line_no[uid, g],
                sql_sha256=digest(step["sql"].encode()), ordered=case["ordered"],
                truncated=step["truncated"], rows_fetched_max101=len(result),
                ordered_fetch_sha256=digest(json.dumps(result, separators=(",", ":")).encode()),
                normalized_fetch_sha256=digest(json.dumps(normalized, separators=(",", ":")).encode()),
                archived_match=bool(scores[uid, g]["outcomes"][n-1]["matched"]),
                replay_match=correct))
    return traces


def t039(db, ddl, sql, raw, scores):
    """Recheck the raw row order and row multiplicities for each matched group."""
    with fixture(db, ddl) as indexed:
        reference = db.execute(sql).fetchall()
        require(reference == indexed.execute(sql).fetchall(), "Reference order changed")
        by_group = {}
        for group in GROUPS:
            if not scores["T039", group]["final"]:
                continue
            statement = raw["T039", group]["attempts"][-1]["sql"]
            before = db.execute(statement).fetchall()
            after = indexed.execute(statement).fetchall()
            by_group[group] = dict(sql=statement, before=before, after=after,
                before_plan=query_plan(db, statement), after_plan=query_plan(indexed, statement),
                before_order=before == reference, after_order=after == reference,
                same_multiset=Counter(before) == Counter(after) == Counter(reference))
        return dict(ddl=ddl, reference_sql=sql, reference=reference,
                    reference_before_plan=query_plan(db, sql), reference_after_plan=query_plan(indexed, sql),
                    by_group=by_group)


def sets(db, prediction, reference):
    def inspect(source):
        a, b = [set(t for (t,) in source.execute("SELECT TrackId FROM PlaylistTrack WHERE PlaylistId=?", (pid,)))
                for pid in (5, 11)]
        got = source.execute(prediction).fetchone()[0]
        expected = source.execute(reference).fetchone()[0]
        require(expected == len(a & b) and got == len(a | b), "Unexpected set operation")
        return dict(left=len(a), right=len(b), left_only=len(a - b), right_only=len(b - a),
                    intersection=len(a & b), union=len(a | b), reference=expected, prediction=got)
    out = {"original": inspect(db)}
    for name, a, b in (("overlap", [1, 2, 3], [2, 3, 4, 5]), ("disjoint", [1, 2], [3]),
                       ("left_only", [1], []), ("right_only", [], [3, 5]), ("same", [2, 3], [2, 3])):
        pairs = [(p, k) for p, ids in ((5, a), (11, b)) for k in ids]
        operations = ["DELETE FROM PlaylistTrack WHERE PlaylistId IN (5,11)"]
        operations.extend(f"INSERT INTO PlaylistTrack(PlaylistId,TrackId) VALUES({p},{k})" for p, k in pairs)
        with fixture(db, operations) as variant:
            out[name] = dict(**inspect(variant), fixture=pairs)
    return out


def five_cases(db, raw, cases, line_no, scores, ddl):
    def prediction(uid):
        return raw[uid, "H"]["attempts"][-1]["sql"]

    detail = {}
    for uid in ("T006", "T007", "T030", "T032", "T039"):
        r = raw[uid, "H"]
        detail[uid] = dict(line=line_no[uid, "H"], question=cases[uid]["question"],
                           reference=cases[uid]["expected"], reference_sql=cases[uid]["sql"],
                           attempts=r["attempts"], delivered=r["calls"][-1]["content"],
                           returned_first_five=db.execute(prediction(uid)).fetchmany(5))
    r = raw["T006", "H"]
    rows = db.execute(prediction("T006")).fetchall()
    preview = rows[:20]
    claims = [(int(k), int(q)) for k, q in re.findall(r"track ID (\d+) with (\d+) units", detail["T006"]["delivered"])]
    require(len(claims) == 5, "Check the T006 extraction")
    detail["T006"].update(plan=json.loads(r["calls"][0]["content"]),
                           validator=json.loads(r["calls"][-2]["content"]), actual_rows=len(rows),
                           preview=preview, claims=claims, claim_ranks=[preview.index(x)+1 for x in claims],
                           wrong_pairs=sum(a != b for a,b in zip(claims, rows[:5])))
    detail["T007"]["set_tests"] = sets(db, prediction("T007"), cases["T007"]["sql"])
    detail["T030"].update(schema=raw["T030", "H"]["schemas"][0],
        foreign_keys={t: db.execute(f"PRAGMA foreign_key_list({t})").fetchall() for t in ("Invoice", "InvoiceLine")})
    change = "UPDATE Invoice SET InvoiceDate='2024-12-31 12:00:00' WHERE InvoiceId=311"
    with fixture(db, [change]) as shifted:
        detail["T032"]["boundary"] = dict(fixture=change, reference=shifted.execute(cases["T032"]["sql"]).fetchall(),
                                          H=shifted.execute(prediction("T032")).fetchall())
    detail["T039"]["index_only"] = t039(db, ddl, cases["T039"]["sql"], raw, scores)
    return detail

def review(frozen):
    require(digest(ATTACHMENT.read_bytes()) == ATTACHMENT_HASH, "Unexpected replay script")
    helper = runpy.run_path(str(ATTACHMENT))
    data = helper["verified_inputs"](frozen)
    raw, scores = (helper["pairs"](data, k) for k in ("raw", "scores"))
    line_no = {key: n for n, key in enumerate(raw, 1)}
    cases = {c["id"]: c for c in map(json.loads, data["evaluation/data/cases.jsonl"].splitlines())}
    db_file = frozen / "data/chinook.db"
    with closing(sqlite3.connect(db_file.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        result = dict(python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                      sqlite_source=db.execute("SELECT sqlite_source_id()").fetchone()[0],
                      input_hashes=helper["HASH"], replay_script=ATTACHMENT_HASH)
        result["attempts"] = attempts(db, helper, raw, scores, cases, line_no)
        result.update(five_cases(db, raw, cases, line_no, scores, helper["INDEX_DDL"]))
        def monetary(source, key, groups):
            return money_case(source, key, cases[key]["sql"], raw, groups, helper["norm"], cases[key])
        result["T014"] = monetary(db, "T014", "ABCDEH")
        result["T028"] = monetary(db, "T028", "H")
        ops = ["UPDATE InvoiceLine SET Quantity=450 WHERE InvoiceLineId=2239",
               "UPDATE Invoice SET Total=(SELECT ROUND(SUM(UnitPrice*Quantity),2) FROM InvoiceLine "
               "WHERE InvoiceId=411) WHERE InvoiceId=411"]
        with fixture(db, ops) as changed:
            result["T028_tie"] = dict(fixture=ops, **monetary(changed, "T028", "FGH"))
    require(digest(db_file.read_bytes()) == helper["HASH"]["data/chinook.db"], "Database changed")
    return result


def aggregate(frozen, evidence, primary, alternate, out):
    paired = (frozen / "phase2/runs/local8/comparison.json").read_bytes()
    require(digest(paired) == PAIRED_HASH, "Unexpected P0 comparison file")
    scores = json.loads(paired)["groups"]
    idx = evidence["T039"]["index_only"]["by_group"]
    affected = [g for g, r in idx.items() if not r["after_order"]]
    augmented = {}
    lines = []
    for g in GROUPS:
        s = scores[g]
        remove = {"T039"} if g in affected else set()
        # First SQL is identical to the last one in A-E. In G/H the first
        # T039 was an execution error, so is not among their first matches.
        before = set(s["first_survived"]) - remove
        after = set(s["survived"]) - remove
        augmented[g] = dict(first=sorted(before), final=sorted(after), gained=sorted(after - before),
                            lost=sorted(before - after), disproved=sorted(set(s["disproved"]) | remove))
        a, b = [replay["group_counts"][g]["replay_match"] for replay in (primary, alternate)]
        lines.append(f"|{g}|{a}|{b}|{len(s['survived'])}|{len(after)}|")
    write_json(out / "index-impact.json", dict(sqlite=primary["sqlite"], comparison_sha256=PAIRED_HASH,
                                               additional_check="T039_index_only", groups=augmented))
    print("H before / after T039", len(scores["H"]["survived"]), len(augmented["H"]["final"]))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", type=Path, default=ROOT.parent / "frozen-P0/AskData-main")
    p.add_argument("--second-python", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "evidence/engine")
    p.add_argument("--details-only", action="store_true")
    args = p.parse_args()
    frozen = args.frozen.resolve()
    first = json.loads(json.dumps(review(frozen)))  # Match the subprocess JSON representation of SQL tuples.
    if args.details_only:
        print(json.dumps(first, ensure_ascii=True))
        return
    require(first["sqlite"] == "3.40.1", "Primary Python must use the P0 SQLite 3.40.1")
    require(args.second_python is not None, "Need another Python interpreter")
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    primary = read_json(ROOT / "evidence/replay-3.40.1.json")
    require(primary["sqlite"] == first["sqlite"] and primary["changes"] == [], "Unexpected original replay")
    prefix = [str(args.second_python.resolve()), "-B", "-I"]
    second = json.loads(subprocess.check_output(
        prefix + [str(Path(__file__).resolve()), "--frozen", str(frozen), "--details-only"]))
    require(second["sqlite"] != first["sqlite"], "The same SQLite engine was selected twice.")
    # The supplied script writes a temporary, byte-identical DB copy, removed upon exit.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        other = json.loads(subprocess.check_output(prefix + [str(ATTACHMENT), str(frozen)],
                                    env={**os.environ, "TEMP": tmp, "TMP": tmp}))
    require(other["sqlite"] == second["sqlite"], "Replay and detail engine mismatch")
    pairs = []
    for details, replay in [(first, primary), (second, other)]:
        require(replay["executed_replayed"] == 430 and not replay["reference_differences"], "Replay differs")
        traces = details.pop("attempts")
        pairs.append(traces)
        changed = [{k: r[k] for k in ("group", "id", "attempt", "replay_match")}
                   for r in traces if r["replay_match"] != r["archived_match"]]
        require(len(traces) == replay["executed_replayed"] and changed == replay["changes"], "Attempt mismatch")
        (out / f"attempts-{details['sqlite']}.jsonl").write_bytes(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in traces).encode())
        for field in ("T014", "T028", "T028_tie"):
            require(details[field]["oracle"] == first[field]["oracle"], field + " cents changed")
        require(details["T028_tie"]["by_group"]["H"]["rows"] == replay["T028_tie"]["H"], "T028 changed")
        require(details["T032"]["boundary"]["H"] == replay["T032_date_boundary"]["H"], "T032 changed")
        for group, row in replay["T039_index_only"]["by_group"].items():
            require(details["T039"]["index_only"]["by_group"][group]["after"] == row["after"], "T039 changed")
        write_json(out / f"details-{details['sqlite']}.json", details)
    write_json(out / f"replay-{other['sqlite']}.json", other)
    differences = []
    for a, b in zip(*pairs):
        identity = ("id", "group", "attempt", "line", "sql_sha256")
        require(all(a[k] == b[k] for k in identity), "Unpaired SQL")
        if a["ordered_fetch_sha256"] != b["ordered_fetch_sha256"]:
            differences.append(dict(**{k:a[k] for k in identity}, truncated=a["truncated"],
                normalized_diff=a["normalized_fetch_sha256"] != b["normalized_fetch_sha256"],
                before=a["replay_match"], after=b["replay_match"]))
    write_json(out / "version-deltas.json", dict(before=first["sqlite"], after=second["sqlite"],
               compared=len(pairs[0]), max_fetched=101, count=len(differences), changes=differences))
    rows = aggregate(frozen, first, primary, other, out)
    print("primary", primary["sqlite"], primary["changes"], "alternate", other["sqlite"], other["changes"])
    print(rows)


if __name__ == "__main__":
    main()
