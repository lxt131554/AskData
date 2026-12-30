"""Check serialization fidelity on the archived H candidates and verify the A pilot offline."""
from collections import Counter
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
from pathlib import Path

from backend.sql.sql_executor import execute_sql
from backend.summary.summarizer import table_answer
from backend.validation.constraints import check_result
from evaluation.common import cases, matches
from phase2.bailian import cost, totals, BASE, MODEL
from phase2.bench import rows
from phase2.prepare import ROOT, digest
from phase2.score import score_run


def verify_pilot():
    from phase2.compare import recorded_source
    root=ROOT/"evidence/dashscope"
    p=root/"voucher_01"
    config=json.loads((p/"run.json").read_text(encoding="utf8"))
    assert config["target"]==dict(url=BASE,enable_thinking=False,stream=False)
    assert config["ids"]==["D001","D002"] and config["temperature"]==0
    assert config["provider"]=="dashscope" and config["model"]==MODEL and config["fallback"] is None
    assert config["stage"]=="pilot" and config["groups"]=="A"
    assert sha256(json.dumps(config["sources"],sort_keys=True).encode()).hexdigest()==config["version"]
    assert all(digest(recorded_source(config,k))==v for k,v in config["sources"].items() if not k.startswith(".models/"))
    ledger=rows(root/"ledger.jsonl")
    pilot=[e for e in ledger if e["batch"]=="voucher_01"]
    dispatch=rows(p/"dispatch.jsonl")
    raw=rows(p/"raw.jsonl")
    assert len(raw)==len(dispatch)==2 and len(pilot)==4
    gold={c["id"]:c for c in cases("dev")}
    est=reserved=0
    report=[]
    for i,(r,d) in enumerate(zip(raw,dispatch)):
        t=gold[r["id"]]
        a,=r["attempts"]
        c,=r["calls"]
        k=[r["id"],r["group"]]
        bound,paid=pilot[2*i:2*i+2]
        assert k==d["key"]==bound["key"]==paid["key"]==[config["ids"][i],"A"]
        assert c["global_number"]==d["global_number"]==bound["n"]==paid["n"]
        assert r["version"]==config["version"] and r["success"] and a["executed"] and not a["truncated"]
        assert c["model"]==MODEL and c["http_status"]==200 and c["finish"]=="stop" and not c["reasoning_tokens"]
        actual=execute_sql(a["sql"])
        assert matches(t,actual)
        inp,out=c["input_tokens"],c["output_tokens"]
        hit=c["cached_tokens"] or 0
        assert 0<=hit<=inp and cost(inp,out)==paid["micro_cny"]==c["micro_cny"]
        est+=cost(inp,out)-11*hit
        reserved+=cost(inp,out)
        report.append(dict(id=r["id"],request_id=c["request_id"],
            end_beijing=datetime.fromisoformat(r["end"]).astimezone(timezone(timedelta(hours=8))).isoformat(),
            question=t["question"],sql=a["sql"],expected=t["expected"],returned=actual["rows"],
            input_tokens=inp,output_tokens=out,cached=hit,
            list_cny=cost(inp,out)/1e6,est_cny=(cost(inp,out)-11*hit)/1e6,provider_bill_cny=None,
            call_ms=c["ms"],pipeline_ms=r["ms"]))
    assert reserved==totals(pilot)["micro_cny"]
    result=dict(rows=report,tariff="https://help.aliyun.com/zh/model-studio/deepseek-v4-pro",
                estimated_cny_before_voucher=est/1e6,unadjusted_cny=reserved/1e6,
                billed_cny=None,voucher_deduction_cny=None,remaining_calls_at_pilot=650-len(raw))
    (p/"billing.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("Estimated CNY, cache included", est/1e6,"without discounts",reserved/1e6)


def delivery():
    out=ROOT/"evidence/fixed"
    cases_by_id={c["id"]:c for c in cases("test")}
    result=[]
    for rec in rows(out/"questions.jsonl"):
        if not rec["arms"]["p0"]["released"]:
            continue
        a=rec["attempts"][-1]
        data=execute_sql(a["sql"])
        assert data["success"]
        rule=check_result(rec["question"],a["sql"],data)
        assert rule==a["gate"]
        mode="blocked"
        text=None
        faithful=None
        if rule["action"]=="accept":
            text=table_answer(data)
            if not data["rows"]:
                mode="empty"
                faithful=text=="本次查询未返回记录。"
            elif "\n" in text:
                mode="inline"
                faithful=json.loads(text.split("\n",1)[1])==dict(
                    columns=data["columns"],rows=[list(r) for r in data["rows"]])
            else:
                mode="table_only"
                faithful=text==f"查询结果，已返回 {len(data['rows'])} 行。请按下方表格的原始顺序查看。"
            assert faithful
        result.append(dict(id=rec["id"],mode=mode,checks=rule,faithful=faithful,text=text,
                           matched=matches(cases_by_id[rec["id"]],data)))
    assert len(result)==53
    print("Delivery",Counter(r["mode"] for r in result),"matched among delivered",
          sum(r["matched"] and r["faithful"] is True for r in result))
    (out/"rendering.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in result),encoding="utf8")


if __name__=="__main__":
    verify_pilot()
    delivery()
