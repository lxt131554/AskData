"""Offline paired retrieval analysis. Only this evaluator reads referenced tables."""
from contextlib import closing
from time import perf_counter
from pathlib import Path
import tempfile
import sqlite3
import json
from backend.schema.parser import parse_db
from backend.paired import Catalog,ROOT
from backend.retrieval.local_index import LocalIndex
from paired.score import DEV,read
from v21.search import Business,search
from backend.cot.schema_graph import SchemaBudgetExceeded

EXTRA={
"sales":[("有退单的交易单金额",["Refunds","Orders"]),("哪些订单有过返款",["Orders","Refunds"]),
         ("只看付款订单编号",["Orders"]),("各客户的账单地",["People","Orders"])],
"stock":[("库存异动编号预览",["Moves"]),("显示进出记录",["Moves"]),
         ("查询货位现存量",["Bins"]),("每个库位的锁定单数",["Bins","Holds"])]}


def measure(cat,q,refs,new,budget=8192):
    e={}
    start=perf_counter()
    try:
        search(cat,q,0,e,enhanced=new,budget=budget)
    except SchemaBudgetExceeded:
        return dict(reason="schema_budget",complete=False)
    e["ms"]=round((perf_counter()-start)*1000,3)
    tables=set(e["tables"])
    missing=refs-tables
    lost={}
    for t in missing:
        if not any(x[0]==t for x in e["keyword"]+e["vector"]):
            stage="recall"
        elif not any(x[0]==t for x in e["rrf"][:e["fusion_k"]]):
            stage="fusion_top_k"
        else:
            stage="rerank_top_k"
        lost[t]=stage
    e.update(complete=not missing,lost=lost,irrelevant=sorted(tables-refs),
             bfs_completed=bool(not missing and refs.intersection(e["bridges"])),
             bfs_reference=sorted(refs.intersection(e["bridges"])))
    return e


def summarize(rows,arm):
    data=[r[arm] for r in rows]
    n=len(data)
    return dict(n=n,complete=sum(r["complete"] for r in data),
        avg_tables=round(sum(len(r["tables"]) for r in data)/n,3),
        unrelated=sum(len(r["irrelevant"]) for r in data),
        bytes=sum(r["schema_bytes"] for r in data),
        ms=round(sum(r["ms"] for r in data),3),
        bridges=sum(bool(r["bridges"]) for r in data),
        bridge_ref=sum(bool(r["bfs_reference"]) for r in data),
        bridge_completed=sum(r["bfs_completed"] for r in data),
        retained=sum(bool(r["retained"]) for r in data),sql_repairs=None)


def stress():
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"warehouse.db"
        with closing(sqlite3.connect(path)) as db:
            for i in range(90):
                db.execute(f"CREATE TABLE Warehouse{i:02}(id INTEGER PRIMARY KEY,qty INTEGER, code TEXT, note TEXT)")
            db.executescript("CREATE TABLE Bins(id INTEGER PRIMARY KEY,qty INTEGER);"
                             "CREATE TABLE Moves(id INTEGER PRIMARY KEY,bin_id REFERENCES Bins(id),delta INTEGER);"
                             "INSERT INTO Bins VALUES(1,4);INSERT INTO Moves VALUES(1,1,4)")
        old=Catalog.__new__(Catalog)
        old.fields=parse_db(str(path),"stress",use_cache=False)
        old.permissions={f["table_name"]:["*"] for f in old.fields}
        old.index=LocalIndex(old.fields)
        new=Business.__new__(Business)
        new.fields=[f.copy() for f in old.fields]
        new.permissions=old.permissions
        new.enrich()
        from backend.cot.schema_graph import build_schema_graph
        full=build_schema_graph(new.fields,fields=new.fields,allowlist=new.permissions,max_schema_tokens=100000)
        cases=[]
        for budget in (100,600,8192):
            for q,ref in [("货位库存异动",{"Bins","Moves"}),("Warehouse21 code",{"Warehouse21"})]:
                cases.append(dict(q=q,budget=budget,full_fits=budget>=full["schema_bytes"],
                    old=measure(old,q,ref,False,budget),new=measure(new,q,ref,True,budget)))
        return dict(tables=len(new.permissions),full_bytes=full["schema_bytes"],cases=cases)


def analyze():
    rows=[]
    extra=[]
    for name in ("sales","stock"):
        old,new=Catalog(name),Business(name)
        prior=read(ROOT/"evidence/p2"/(name+"_E")/"probe.jsonl")
        with closing(sqlite3.connect(old.path.as_uri()+"?mode=ro",uri=True,cached_statements=0)) as db:
            refs=set()
            def auth(op,t,*args):
                if op==sqlite3.SQLITE_READ:
                    refs.add(t)
                return sqlite3.SQLITE_OK
            db.set_authorizer(auth)
            for q,key,history in zip(read(DEV/"inputs"/(name+".jsonl")),read(DEV/"labels"/(name+".jsonl")),prior,strict=True):
                if not key["sql"]:
                    continue
                refs.clear()
                db.set_authorizer(auth)
                db.execute(key["sql"]+" /* "+key["id"]+" */").fetchall()
                assert refs, key["id"]
                before=measure(old,q["question"],refs,False)
                after=measure(new,q["question"],refs,True)
                archived=history["trace"][0]
                assert before["tables"]==archived["tables"] and before["schema_bytes"]==archived["schema_bytes"]
                rows.append(dict(**q,refs=sorted(refs),old=before,new=after))
        for q,want in EXTRA[name]:
            extra.append(dict(q=q,refs=want,old=measure(old,q,set(want),False),new=measure(new,q,set(want),True)))
    assert sum(r["old"]["complete"] for r in rows)==31
    return dict(before=summarize(rows,"old"),after=summarize(rows,"new"),
        gained=[r["id"] for r in rows if r["new"]["complete"] and not r["old"]["complete"]],
        lost=[r["id"] for r in rows if r["old"]["complete"] and not r["new"]["complete"]],
        synonym_before=summarize(extra,"old"),synonym_after=summarize(extra,"new"),
        rows=rows,extra=extra,stress=stress())


if __name__=="__main__":
    data=analyze()
    (ROOT/"evidence/p21/search.json").write_bytes(json.dumps(data,ensure_ascii=False,indent=2).encode())
    print({k:v for k,v in data.items() if k not in ("rows","extra","stress")})
    print([(r["id"],r["old"]["lost"]) for r in data["rows"] if r["old"]["lost"]])
