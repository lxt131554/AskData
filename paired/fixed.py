"""Same archived executable candidate before/after the shared output guard."""
import os
if os.getenv("ASKDATA_OFFLINE")!="1":
    raise RuntimeError("Set ASKDATA_OFFLINE=1")
import json
from paired.offline import Script, Catalog, ServiceRun, Settings, ROOT, digest, read
from backend.service import public_response
from backend.sql.sql_executor import execute_sql
from backend.validation.constraints import check_result
from backend.summary.summarizer import table_answer
from paired.score import norm


def fixed():
    cat = Catalog("chinook")
    cases = {r["id"]:r for r in read(ROOT/"evaluation/data/cases.jsonl") if r["split"]=="test"}
    rows = []
    sources = {}
    for batch in ("core_01","bfs_01"):
        path = ROOT/"evidence/dashscope"/batch/"raw.jsonl"
        sources[batch] = digest(path.read_bytes())
        for r in read(path):
            q = cases[r["id"]]
            key = dict(id=r["id"],group=r["group"],new_judge="untested",historical_final=r["success"])
            candidate = next((a for a in r["attempts"] if a["executed"]),None)
            if not candidate:
                rows.append(dict(**key,status="no_executable_candidate"))
                continue
            sql = candidate["sql"]
            result = execute_sql(sql,db_path=cat.path,allowlist=cat.permissions,
                                 max_rows=100,max_bytes=1048576,timeout_seconds=5)
            if not result["success"] or candidate["row_count"]!=result["row_count"]:
                raise ValueError(("historical drift",key))
            matched = not result["truncated"] and norm(result["rows"],q["ordered"])==norm(q["expected"],q["ordered"])
            gate = check_result(q["question"],sql,result)
            preview = gate["action"]=="preview"
            show = gate["action"]!="reject"
            summary = table_answer(result,preview=preview) if show else None
            # Check the same candidate also traverses the actual business gates.
            # Force SQL via the transport only, never present it as new generation.
            script = Script([sql])
            out = ServiceRun(cat,Settings("chinook","A"),script)(q["question"])
            response = public_response(out,r["id"]).model_dump()
            assert len(script.calls)==1 and response["success"]==show, (key,out["exit_reason"])
            if show:
                assert result["rows"]==response["rows"] and summary==response["analysis"]
            rows.append(dict(**key,status="evaluated",sql=sql,call=candidate["call"],
                db_sha=digest(cat.path.read_bytes()),question_sha=digest(q["question"].encode()),
                matched=matched,old_judge=candidate["verdict"] or "untested",
                execution_only=True,guard=gate,shown=show,analysis=summary,
                rows=response["rows"],columns=response["columns"]))
    assert len({(r["id"],r["group"]) for r in rows})==len(rows)==300
    counts = {}
    for group in "ADEFH":
        part = [r for r in rows if r["group"]==group and r["status"]=="evaluated"]
        counts[group] = dict(executable=len(part),before_match=sum(r["matched"] for r in part),
            delivered=sum(r["shown"] for r in part),wrong_after=sum(r["shown"] and not r["matched"] for r in part),
            rejected_match=[r["id"] for r in part if r["matched"] and not r["shown"]],
            rejected_mismatch=[r["id"] for r in part if not r["matched"] and not r["shown"]])
    return dict(source_sha=sources,counts=counts,rows=rows)


if __name__=="__main__":
    print(json.dumps(fixed(),ensure_ascii=False,indent=2))
