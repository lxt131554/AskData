"""Offline-only adjudication. No model, network or key dependencies."""
from collections import Counter
from contextlib import closing
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from pathlib import Path
import json
import sqlite3
import re
from difflib import SequenceMatcher

BASE = Path(__file__).resolve().parent
DEV = BASE/"dev-v1"


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def hashes():
    paths = [BASE/"build.py",BASE/"score.py",*sorted(DEV.glob("*/*"))]
    return {p.relative_to(BASE).as_posix():sha256(p.read_bytes()).hexdigest() for p in paths}


def check_freeze():
    if hashes()!=json.loads((BASE/"freeze.json").read_text(encoding="utf8")):
        raise ValueError("Development set/scorer changed")


def single(value):
    return [[value]]


def sales(db):
    people = {k:(name,home) for k,name,home,_ in db.execute("SELECT * FROM People")}
    orders = {k:(who,bill,paid,cost) for k,who,bill,paid,cost in db.execute("SELECT * FROM Orders")}
    items = dict(db.execute("SELECT * FROM Items"))
    lines = [(orders[o][0],items[i],qty) for _,o,i,qty in db.execute("SELECT * FROM Lines")]
    refs = list(db.execute("SELECT * FROM Refunds"))
    by_id = Counter(row[0] for row in orders.values())
    by_name = Counter(people[row[0]][0] for row in orders.values())
    states = Counter(row[1] for row in orders.values())
    amounts = [row[-1] for row in orders.values()]
    buyers = sorted(w for w,f,_ in lines if f=="MP3")
    def rounded(cents):
        return (Decimal(cents)/100).quantize(Decimal("0.1"),rounding=ROUND_HALF_UP)
    gross = sum(orders[o][-1] for o in {o for _,o,_ in refs})
    return [
        sorted(by_name.items()), [(i,people[i][0],n) for i,n in sorted(by_id.items())],
        single(sum(q for _,f,q in lines if f in ("MP3","MPEG audio"))),
        single(sum(q for _,f,q in lines if f=="MP3")),
        single(sum(h in ("京","北京") for _,h in people.values())),
        single(sum(h=="北京" for _,h in people.values())),
        [[k] for k,(w,*_) in sorted(orders.items()) if people[w][1]=="上海"],
        [[k] for k,(_,b,*_) in sorted(orders.items()) if b=="上海"],
        sorted((b,n) for b,n in states.items() if b is not None),
        sorted(states.items(),key=lambda x:x[0] or ""),
        single(sum(c for _,_,d,c in orders.values() if d[:7]=="2026-01")),
        single(sum(c for _,_,d,c in orders.values() if d[:7]=="2026-01" and int(d[8:10])<31)),
        single(float(sum(map(rounded,amounts)))),single(float(rounded(sum(amounts)))),
        [[k] for k in sorted(set(buyers))], [[k] for k in buyers],
        single(gross),single(gross-sum(c for _,_,c in refs)), None,
        [(b,n) for b,n in states.items() if b and n>1]]


def stock(db):
    owners = {i:o for i,_,o in db.execute("SELECT * FROM Depots")}
    bins = {i:(owners[d],q,r) for i,d,_,q,r in db.execute("SELECT * FROM Bins")}
    moves = list(db.execute("SELECT * FROM Moves"))
    positive = [b for _,b,d in moves if d>0]
    ids = sorted(bins)
    large = [[i] for i in ids if bins[i][1]>100]
    ledger = [[k] for k,_,_ in sorted(moves)]
    return [None,single(sum(q-r for _,q,r in bins.values())),
            [(i,bins[i][1]) for i in ids],[(i,bins[i][1]-bins[i][2]) for i in ids],
            [[i] for i in sorted(ids,key=lambda i:(-bins[i][1],i))[:2]],
            [(bins[i][1],i) for i in sorted(ids,key=lambda i:(bins[i][1],-i))[:2]],
            large,single(len(large)),ledger,ledger,
            single(sum(max(d,0) for _,_,d in moves)),single(sum(d for _,_,d in moves)),
            sorted(Counter(bins[b][0] for b in positive).items()),
            sorted(Counter(bins[b][0] for b in set(positive)).items()),
            [(i,bins[i][2]) for i in ids],
            sorted(Counter(b for _,b,_ in db.execute("SELECT * FROM Holds")).items())]


def norm(rows, ordered):
    if rows is None:
        return None
    values = [tuple(round(v,6) if type(v) is float else v for v in row) for row in rows]
    return values if ordered else Counter(values)


def score(label, response, expected=None):
    action = label["action"]
    if action=="clarify":
        return not response["success"] and response["exit_reason"]=="clarify"
    if action=="incomplete_result":
        return not response["success"] and response["exit_reason"]=="incomplete_result"
    if not response["success"] or response["truncated"]!=(action=="preview"):
        return False
    rows = label["expected"] if expected is None else expected
    if action=="preview":
        if "partial_preview" not in response["warnings"]:
            return False
        rows = rows[:100]
    return norm(response["rows"],label["ordered"])==norm(rows,label["ordered"])


def verify():
    report = {}
    for entry in read(DEV/"labels/variants.jsonl"):
        domain = entry["domain"]
        qs,keys = [read(DEV/part/(domain+".jsonl")) for part in ("inputs","labels")]
        assert all(set(q)=={"id","question"} for q in qs)
        assert len(set(q["id"] for q in qs))==len(qs)
        groups = Counter(k["family"] for k in keys)
        assert set(groups.values())=={2}
        seen = []
        for q,k in zip(qs,keys,strict=True):
            assert q["id"]==k["id"]
            text = re.sub(r"[\W\d_]+","",q["question"].lower())
            for old,family in seen:
                assert old!=text and (family==k["family"] or SequenceMatcher(None,text,old).ratio()<0.80)
            seen.append((text,k["family"]))
        report[domain]=dict(questions=len(qs),families=len(groups),actions=dict(Counter(k["action"] for k in keys)),checks={})
        with closing(sqlite3.connect((DEV/"inputs"/(domain+".db")).as_uri()+"?mode=ro",uri=True)) as source:
            for variant,script in {"base":"",**entry["changes"]}.items():
                with closing(sqlite3.connect(":memory:")) as db:
                    source.backup(db)
                    db.execute("PRAGMA foreign_keys=ON")
                    db.executescript(script)
                    assert not db.execute("PRAGMA foreign_key_check").fetchall()
                    db.execute("PRAGMA query_only=ON")
                    expected = (sales if domain=="sales" else stock)(db)
                    checks = []
                    for k,want in zip(keys,expected,strict=True):
                        order = k["ordered"]
                        got = db.execute(k["sql"]).fetchall() if k["sql"] else None
                        assert norm(got,order)==norm(want,order), (k["id"],variant,got,want)
                        if variant=="base":
                            assert norm(got,order)==norm(k["expected"],order)
                        elif k["sql"]:
                            assert variant in k["variants"]
                        if got is not None:
                            checks.append(dict(id=k["id"],rows=len(got),changed=norm(got,order)!=norm(k["expected"],order),
                                               expected=got))
                    report[domain]["checks"][variant]=checks
    return report


if __name__=="__main__":
    check_freeze()
    print(json.dumps(verify(),ensure_ascii=False,indent=2))
