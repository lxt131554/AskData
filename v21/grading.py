"""Private scoring stage. Only trusted synthetic fixtures, never production connections."""
from contextlib import closing
from pathlib import Path
from functools import lru_cache
import json
import sqlite3
import tempfile
from backend.paired import ROOT,DATA,DBS,digest
from backend.sql.sql_executor import execute_sql
from paired.score import DEV,read,norm,sales,stock,check_freeze

HERE=ROOT/"v21/dev-v2"
NEG=json.loads((HERE/"labels/negatives.json").read_bytes())
EXTRA={
 "sales":{
 "new_buyer":"INSERT INTO Lines VALUES(10,5,1,1)",
 "calendar":"INSERT INTO Orders VALUES(6,4,'上海','2026-01-30 23:59:59',115); INSERT INTO Lines VALUES(8,6,3,1); UPDATE People SET home='上海' WHERE id=3",
 "day_cut":"INSERT INTO Orders VALUES(6,3,'上海','2026-01-31 00:00:00',205); INSERT INTO Lines VALUES(8,6,2,1)"},
 "stock":{
 "new_bin":"INSERT INTO Bins VALUES(36,21,'D',2,0); INSERT INTO Moves VALUES(109,36,2)",
 "above":"UPDATE Bins SET qty=101 WHERE id=35",
 "ties":"UPDATE Bins SET qty=2 WHERE id=34; UPDATE Bins SET qty=9 WHERE id=35",
 "tail":"INSERT INTO Moves VALUES(500,32,4)"}}
LABELS={x["id"]:x for name in ("sales","stock") for x in read(DEV/"labels"/(name+".jsonl"))}
CHANGES={r["domain"]:r["changes"] for r in read(DEV/"labels/variants.jsonl")}


def variants(name):
    out={"base":"",**CHANGES[name],**EXTRA[name]}
    if name=="stock":
        # Keep the original supply as a diagnostic, pair its reservation in the
        # scored copy. A join on Holds must not be penalized for inconsistent data.
        out["supply_balanced"]=out["supply"]+"; INSERT INTO Holds VALUES(6,34,1)"
    for uid,n in NEG.items():
        if uid.startswith(name+"-") and n["change"] not in out.values():
            out["probe-"+uid]=n["change"]
    return out


class Fixtures:
    def __init__(self,root):
        check_freeze()
        self.paths={}
        self.expected={}
        self.acl={}
        for name in ("sales","stock"):
            data=(DATA/(name+".db")).read_bytes()
            if digest(data)!=DBS[name]:
                raise ValueError("database mismatch")
            for variant,change in variants(name).items():
                p=Path(root)/(name+variant+".db")
                p.write_bytes(data)
                self.paths[name,variant]=p
                with closing(sqlite3.connect(p)) as db:
                    db.execute("PRAGMA foreign_keys=ON")
                    db.executescript(change)
                    assert not db.execute("PRAGMA foreign_key_check").fetchall()
                    db.execute("PRAGMA query_only=ON")
                    tables=[t for t, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
                    self.acl[name]={t:[col[1] for col in db.execute(f"PRAGMA table_info({t})")
                                    if col[1] not in ("phone","private_note")] for t in tables}
                    if name=="sales":
                        assert not db.execute("SELECT id FROM Orders o WHERE cents<0 OR cents<(SELECT sum(cents) FROM Refunds WHERE order_id=o.id)").fetchall()
                        assert not db.execute("SELECT id FROM Lines WHERE qty<=0").fetchall()
                    else:
                        assert not db.execute("SELECT id FROM Bins WHERE qty<reserved OR reserved<0").fetchall()
                        # Legacy supply was frozen with an unmatched reservation. Never alter v1.
                        if variant!="supply":
                            assert not db.execute("SELECT id FROM Bins b WHERE reserved<>coalesce((SELECT sum(qty) FROM Holds WHERE bin_id=b.id),0)").fetchall()
                    controls=(sales if name=="sales" else stock)(db)
                    keys=[k for k in LABELS.values() if k["id"].startswith(name+"-")]
                    for k,want in zip(keys,controls,strict=True):
                        if not k["sql"]:
                            continue
                        cursor=db.execute(k["sql"])
                        rows=cursor.fetchall()
                        assert norm(rows,k["ordered"])==norm(want,k["ordered"]), (k["id"],variant)
                        if variant=="base":
                            assert norm(rows,k["ordered"])==norm(k["expected"],k["ordered"])
                        self.expected[k["id"],variant]=(list(map(list,rows)),[c[0] for c in cursor.description])

    @lru_cache(maxsize=1024)
    def compare(self,uid,sql,variant):
        name=uid.split("-")[0]
        if not sql:
            return dict(match=None,reason="no_candidate")
        rows,cols=self.expected[uid,variant]
        result=execute_sql(sql,db_path=self.paths[name,variant],allowlist=self.acl[name],
                           max_rows=512,max_bytes=1048576,timeout_seconds=1)
        if not result["success"] or result["truncated"]:
            return dict(match=None,reason=result.get("error_code") or "scorer_cap")
        order=LABELS[uid]["ordered"]
        shape=len(cols)==len(result["columns"])
        if not rows:
            # SQLite labels alone are insufficient (SELECT qty AS id). Check a populated
            # sibling below and require the same physical projection on empty output.
            shape=shape and physical(result["columns"],sql)==physical(cols,LABELS[uid]["sql"])
        ok=shape and norm(rows,order)==norm(result["rows"],order)
        return dict(match=ok,shape=shape,count=result["row_count"],columns=result["columns"],
                    rows=result["rows"] if len(result["rows"])<12 else None)

    def candidate(self,uid,sql):
        if not LABELS[uid]["sql"] or not sql:
            return dict(base=None,variants={},robust=None)
        name=uid.split("-")[0]
        results={v:self.compare(uid,sql,v) for v in variants(name)}
        base=results.pop("base")["match"]
        verdicts=[x["match"] for v,x in results.items() if v!="supply"]
        if "supply" in results:
            results["supply"]={**results["supply"],"diagnostic_only":True}
        return dict(base=base,variants=results,robust=False if False in verdicts else
                    None if None in verdicts else True)

    def grade(self,uid,response,sql):
        k=LABELS[uid]
        action=k["action"]
        ok=response["success"]
        reason=response["exit_reason"]
        delivered=None
        if action in ("answer","preview"):
            preview=action=="preview"
            valid=ok and reason=="success" and response["truncated"]==preview
            if preview:
                valid=valid and "partial_preview" in response["warnings"] and "预览" in (response["analysis"] or "")
            rows,cols=self.expected[uid,"base"]
            delivered=bool(valid and response.get("sql")==sql and
                response["row_count"]==len(response["rows"]) and
                len(response["columns"])==len(cols) and
                norm(response["rows"],k["ordered"])==norm(rows[:100],k["ordered"]))
            if delivered and (preview or not rows):
                delivered=(physical(response["columns"],sql)==physical(cols,k["sql"]) and
                           [c.casefold() for c in response["columns"]]==[c.casefold() for c in self.compare(uid,sql,"base").get("columns",[])])
        else:
            valid=not ok and reason==action and not response.get("rows") and not response.get("sql")
        cand=self.candidate(uid,sql)
        strict=bool(valid and delivered is not False and
                    (action=="clarify" or (cand["base"] is True and cand["robust"] is True)))
        return dict(action=action,action_ok=bool(valid),delivery_match=delivered,
                    sql=cand,strict=strict,loss=0 if strict else 5 if ok else 1)


def physical(names,sql):
    from sqlglot import parse_one,exp
    tree=parse_one(sql,read="sqlite")
    cols=[e.unalias() for e in tree.selects]
    return [e.name.casefold() if isinstance(e,exp.Column) else e.sql() for e in cols] or names


def diagnostics():
    with tempfile.TemporaryDirectory() as tmp:
        f=Fixtures(tmp)
        cases={}
        changed=[]
        total=0
        extra={
          "sales-11":"SELECT sum(cents) FROM Orders WHERE paid_at BETWEEN '2026-01-01' AND '2026-01-31'",
          "sales-13":"SELECT sum(cents) FROM Orders",
          "sales-16":"SELECT DISTINCT o.person_id FROM Orders o JOIN Lines l ON o.id=l.order_id JOIN Items i ON i.id=l.item_id WHERE i.format='MP3' ORDER BY o.person_id",
          "stock-05":"SELECT id FROM Bins ORDER BY qty DESC,id DESC LIMIT 2",
          "stock-07":"SELECT qty AS id FROM Bins WHERE qty>100",
          "stock-10":"SELECT id FROM Moves ORDER BY id DESC"}
        for uid,k in LABELS.items():
            if not k["sql"]:
                continue
            name=uid.split("-")[0]
            checks={}
            for v in variants(name):
                r=f.compare(uid,k["sql"],v)
                assert r["match"], (uid,v)
                total+=1
                checks[v]=f.expected[uid,v][0]
            if any(norm(x,k["ordered"])!=norm(checks["base"],k["ordered"]) for x in checks.values()):
                changed.append(uid)
            item=dict(reference=checks)
            if uid in NEG:
                wrong=NEG[uid]["wrong"]
                good=NEG[uid]["equivalent"]
                item["bad"]={v:f.compare(uid,wrong,v) for v in checks}
                item["equivalent"]={v:f.compare(uid,good,v) for v in checks}
                assert all(x["match"] for x in item["equivalent"].values())
                assert all(item["bad"][v]["match"] for v in ["base",*CHANGES[name]])
                assert any(x["match"] is False for x in item["bad"].values())
            if uid in extra:
                item["extra"]=dict(sql=extra[uid],result=f.candidate(uid,extra[uid]))
                assert item["extra"]["result"]["base"] is False
            cases[uid]=item
        control=f.grade("stock-09",dict(success=False,exit_reason="incomplete_result",rows=[]),
                        "SELECT delta FROM Moves ORDER BY id")
        assert control["action_ok"] and control["sql"]["base"] is False and not control["strict"]
        return dict(crosschecks=total,scored_checks=total-15,diagnostic_only="stock/supply",
                    changed=changed,wrong_column=control,cases=cases)


if __name__=="__main__":
    data=diagnostics()
    (ROOT/"evidence/p21/scoring.json").write_bytes(json.dumps(data,ensure_ascii=False,indent=2).encode())
    print(data["crosschecks"],len(data["changed"]))
