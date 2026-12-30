"""Offline replay for the December 22 AskData archive. Python 3.10+.
Usage: python -B AskData_P1_replay.py /path/to/P1
No network, model, package imports from the project, or writes to the archive.
"""
from collections import Counter
from contextlib import closing
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sqlite3
import sys

GROUPS = "ADEFH"
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
if not (ROOT / 'evidence/dashscope').is_dir() and (ROOT/'P1').is_dir():
    ROOT = ROOT/'P1'
CLOUD = ROOT/'evidence/dashscope'
REVIEW = ROOT/'evidence/cloud_review'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def authorize(op, a, b, db, source):
    if op in (sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if op == sqlite3.SQLITE_FUNCTION and (b or "").lower() not in {"load_extension","readfile","writefile"}:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def lock(db):
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA query_only=ON")
    db.set_authorizer(authorize)


def query(db, sql):
    remaining = 10000
    def cap():
        nonlocal remaining
        remaining -= 1
        return remaining < 0
    db.set_progress_handler(cap, 10000)
    try:
        return db.execute(sql).fetchmany(101)
    finally:
        db.set_progress_handler(None, 0)


def norm(rows, case):
    data = [tuple(round(v, 6) if isinstance(v, float) else v for v in row) for row in rows]
    return data if case["ordered"] else Counter(data)


def main(db):
    cases = {q["id"]:q for q in lines(ROOT/"evaluation/data/cases.jsonl") if q["split"]=="test"}
    check(len(cases)==60,"unexpected test split")
    print("SQLite", sqlite3.sqlite_version)
    for uid, q in cases.items():
        check(norm(query(db,q["sql"]),q)==norm(q["expected"],q), "reference drift "+uid)
    stats = {g:Counter() for g in GROUPS}
    final_sql, keys, cover, good, ms = {},set(),set(),set(),{g:[] for g in GROUPS}
    for batch in ("core_01","bfs_01"):
        raw, scores = [lines(CLOUD/batch/f) for f in ("raw.jsonl","scores.jsonl")]
        for r,s in zip(raw,scores,strict=True):
            uid,g=r["id"],r["group"]
            key=(uid,g)
            check(key==(s["id"],s["group"]) and key not in keys, key)
            keys.add(key)
            q=cases[uid]
            covered=set(q["tables"]) <= set(r["schemas"][0]["tables"])
            check(covered==s["all_tables"], key)
            if covered:
                cover.add(key)
            match=False
            t=stats[g]
            ms[g].append(r["ms"])
            for a,o in zip(r["attempts"],s["outcomes"],strict=True):
                match=False
                if a["executed"]:
                    t['replayed']+=1
                    rows=query(db,a["sql"])
                    match=not a["truncated"] and len(rows)<=100 and norm(rows,q)==norm(q["expected"],q)
                check(match==o["matched"], ("candidate drift",key))
            passed=bool(r["success"] and match)
            check(passed==s["final"], ("final drift",key))
            if passed:
                good.add(key)
                final_sql[key]=r["attempts"][-1]["sql"]
            t.update(matched=int(passed),delivered=int(r["success"]),covered=int(covered),
                     covered3=int(covered and len(q["tables"])>=3), calls=len(r["calls"]),
                     known_tokens=sum((c.get(k) or 0) for c in r["calls"] for k in ("input_tokens","output_tokens")))
    check(keys==set(product(cases,GROUPS)),"missing outcomes")
    print("test outcomes",len(keys),"replayed SQL",sum(t["replayed"] for t in stats.values()),
          "3+ table cases",sum(len(c["tables"])>=3 for c in cases.values()))
    for g,t in stats.items():
        times=sorted(ms[g])
        print(g,dict(t),"P50/P95 seconds",round(times[29]/1000,2),round(times[56]/1000,2))
    for k in [True,False]:
        ids=sorted(u for u in cases if ((u,"E") in cover and (u,"D") not in cover)==k)
        print("BFS newly covered" if k else "other",len(ids),
              "D vs E matches",*[sum((u,g) in good for u in ids) for g in "DE"],
              "gained",[u for u in ids if (u,"E") in good and (u,"D") not in good],
              "lost",[u for u in ids if (u,"D") in good and (u,"E") not in good])
    # Independent copies. These probes do not change any archived scores.
    probes={
        "T003":["UPDATE Track SET Composer='known' WHERE Composer IS NULL",
                "UPDATE Track SET Composer=NULL, Milliseconds=172003 WHERE TrackId=1",
                "UPDATE Track SET Composer=NULL, Milliseconds=340347 WHERE TrackId=2"],
        "T010":["UPDATE Invoice SET BillingState=NULL WHERE InvoiceId IN "
                "(SELECT InvoiceId FROM Invoice WHERE BillingCountry='USA' AND BillingState<>'CA' ORDER BY InvoiceId LIMIT 10)"],
        "T036":["UPDATE MediaType SET Name='MP3' WHERE MediaTypeId=1 AND Name='MPEG audio file'"],
        "T058":["UPDATE Artist SET Name='Djavan' WHERE Name='Chico Buarque'"],
    }
    for uid,changes in probes.items():
        with closing(sqlite3.connect(":memory:")) as copy:
            db.backup(copy)
            copy.execute("PRAGMA foreign_keys=ON")
            for statement in changes:
                check(copy.execute(statement).rowcount>0, uid+" fixture")
            copy.commit()
            check(not copy.execute("PRAGMA foreign_key_check").fetchall(),uid+" FK")
            lock(copy)
            q=cases[uid]
            ref=query(copy,q["sql"])
            fail={}
            for g in GROUPS:
                rows=query(copy,final_sql[uid,g])
                if norm(rows,q)!=norm(ref,q):
                    fail[g]=rows
            print(uid,"expected",ref,"failed",list(fail),"H",fail.get("H",ref))


if __name__=="__main__":
    path=ROOT/"data/chinook.db"
    before=sha256(path.read_bytes()).hexdigest()
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        lock(db)
        main(db)
    check(before==sha256(path.read_bytes()).hexdigest(),"database changed")
    print("Database hash unchanged",before)
