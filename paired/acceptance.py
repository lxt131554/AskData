"""Engineering acceptance only. Actual loopback requests, no paid dependencies."""
import os
if os.getenv("ASKDATA_OFFLINE")!="1":
    raise RuntimeError("Set ASKDATA_OFFLINE=1")
from concurrent.futures import ThreadPoolExecutor
import json
import time

from checks.test_paired import live,post
from paired.offline import Script,ServiceRun,Settings,Catalog,probe,run,ROOT,metadata,validate,canonical,digest,read

OUT=ROOT/"evidence/p2"


def exercise(cats):
    cases=[
        ("normal","客户编号升序",["SELECT id FROM People ORDER BY id"],{},"success"),
        ("empty","没有匹配",["SELECT id FROM People WHERE id<0"],{},"success"),
        ("retry","查询客户",["SELECT bad_column FROM People","SELECT id FROM People"],{},"success"),
        ("denied","客户信息",["SELECT private_note FROM People"],{},"sql_policy"),
        ("limit","查看客户",["SELECT name FROM People"],dict(max_rows=2),"incomplete_result"),
        ("preview","预览客户",["SELECT name FROM People"],dict(max_rows=2),"success"),
        ("budget","客户",["SELECT bad_column FROM People"],dict(max_calls=1),"call_budget"),
        ("deadline","客户",[lambda role,text:time.sleep(.4) or "SELECT name FROM People"],
         dict(timeout_s=.2),"deadline"),
        ("clarify","按地区统计订单",[],{},"clarify"),
        ("unavailable","客户",[],dict(schema_bytes=1),"schema_budget")]
    results=[]
    for label,q,replies,options,reason in cases:
        script=Script(replies)
        runner=ServiceRun(cats["sales"],Settings("sales","A",**options),script)
        with live(runner) as client:
            response=post(client,q)
        assert response["exit_reason"]==reason
        results.append(dict(scenario=label,question=q,config=runner.effective(),
                            simulated=script.calls,response=response))
    a,b=Script(["SELECT id FROM People ORDER BY id"]),Script([probe,"SELECT id FROM People ORDER BY id"])
    runners=[ServiceRun(cats["sales"],Settings("sales","E"),a),
             ServiceRun(cats["stock"],Settings("stock","H"),b)]
    with live(runners[0]) as x,live(runners[1]) as y,ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(post,c,"People 编号") for c in (x,y)]
        for i,j in enumerate(jobs):
            result=j.result()
            assert result["rows"]==([[11],[12],[13]] if i else [[1],[2],[3],[4]])
            results.append(dict(scenario="concurrent",question="People 编号",
                config=runners[i].effective(),simulated=runners[i].transport.calls,response=result))
    return results


def main():
    cats={k:Catalog(k) for k in ("sales","stock")}
    OUT.mkdir(parents=True,exist_ok=True)
    report={}
    for name,cat in cats.items():
        for group in "AEH":
            full=group=="H"
            cfg=Settings(name,group,full,full,full)
            tag=name+"_"+group
            folder=OUT/tag
            n=run(folder,cat,cfg,"dev-v1",resume=folder.exists())
            rows=read(folder/"probe.jsonl")
            assert n==len(rows)
            assert all(r["response"]["exit_reason"] in ("success","output_conflict","clarify") for r in rows)
            events=[e for r in rows for e in r["trace"] if e["stage"]=="retrieval"]
            report[tag]=dict(questions=n,clarify=sum(r["response"]["exit_reason"]=="clarify" for r in rows),
                simulated_calls=sum(len(r["simulated"]) for r in rows),
                keyword_active=sum(bool(e.get("keyword_hits")) for e in events),
                vector_active=sum(bool(e.get("vector_hits")) for e in events),
                bridges=sum(bool(e.get("bridge_tables")) for e in events),
                summary_model=sum(c["role"]=="summarizer" for r in rows for c in r["simulated"]),
                run_sha=digest((folder/"run.json").read_bytes()))
    http=exercise(cats)
    with (OUT/"http.json").open("x",encoding="utf8") as f:
        json.dump(dict(kind="simulated transport",paid_calls=0,probes=report,http=http),
                  f,ensure_ascii=False,indent=2)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
