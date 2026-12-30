"""Offline positive controls only. Inject references at the SQLite boundary, never in inference."""
import os
if os.getenv("ASKDATA_OFFLINE")!="1":
    raise RuntimeError("Set ASKDATA_OFFLINE=1")
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
from backend.paired import Catalog
from backend.sql.sql_executor import execute_sql
from backend.validation.constraints import check_result
from backend.service import public_response
from backend.summary.summarizer import table_answer
from paired.score import DEV, read, score, check_freeze, sales, stock


def controls():
    check_freeze()
    results=[]
    for d in read(DEV/"labels/variants.jsonl"):
        name=d["domain"]
        cat=Catalog(name)
        keys=read(DEV/"labels"/(name+".jsonl"))
        questions=read(DEV/"inputs"/(name+".jsonl"))
        for variant,script in {"base":"",**d["changes"]}.items():
            with tempfile.TemporaryDirectory() as folder:
                p=Path(folder)/"fixture.db"
                p.write_bytes(cat.path.read_bytes())
                with closing(sqlite3.connect(p)) as db:
                    db.execute("PRAGMA foreign_keys=ON")
                    db.executescript(script)
                    assert not db.execute("PRAGMA foreign_key_check").fetchall()
                    expected=(sales if name=="sales" else stock)(db)
                for q,k,want in zip(questions,keys,expected,strict=True):
                    if k["action"]=="clarify":
                        continue
                    result=execute_sql(k["sql"],db_path=p,allowlist=cat.permissions,max_rows=100,
                                       timeout_seconds=5,max_bytes=1048576)
                    assert result["success"], (k["id"],result["error_code"])
                    gate=check_result(q["question"],k["sql"],result)
                    ok=gate["action"]!="reject"
                    answer=table_answer(result,preview=result["truncated"]) if ok else None
                    reason="incomplete_result" if "truncated" in gate["reasons"] else "output_conflict"
                    response=public_response(dict(success=ok,result=result,analysis=answer,
                            checks=gate,exit_reason=reason),k["id"]).model_dump()
                    passed=score(k,response,expected=want)
                    results.append(dict(id=k["id"],variant=variant,gate=gate,action=k["action"],
                                        delivered=ok,rows=response["row_count"],passed=passed))
        cat.verify()
    return results


if __name__=="__main__":
    rows=controls()
    print(json.dumps(rows,ensure_ascii=False,indent=2))
    assert len(rows)==121 and all(r["passed"] for r in rows)
