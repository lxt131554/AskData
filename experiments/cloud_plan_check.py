"""Static compatibility of the original first planner response with the wider authorized schema."""
from collections import Counter
from hashlib import sha256
import json
import os
from phase2.bench import rows, QUESTION_HASH
from phase2.prepare import ROOT, digest, verify
from evaluation.data.build import require

OUT=ROOT/"evidence/cloud_review"
CORE=ROOT/"evidence/dashscope/core_01"


def run():
    require(not any(k.startswith("ASKDATA_SQL_") for k in os.environ), "Use recorded access settings")
    os.environ["ASKDATA_RETRIEVER"]="onnx"
    verify(inputs_only=True)
    from backend.cot.cot_generator import _parse_cot_output, InvalidPlan, PlanOutsideSchema
    from backend.cot.schema_graph import build_schema_graph,format_schema_graph
    from backend.retrieval.search import retrieve
    from backend.retrieval.local_index import get_local_index
    from phase2.compare import align,read,save
    qfile=ROOT/"phase2/test.jsonl"
    require(digest(qfile)==QUESTION_HASH["test"],"changed question projection")
    questions={r["id"]:r["question"] for r in rows(qfile)}
    raw=rows(CORE/"raw.jsonl")
    align(CORE,read(CORE/"run.json"),raw)
    index=get_local_index()
    out=[]
    for item in raw:
        if item["group"]!="H":
            continue
        uid=item["id"]
        first=item["calls"][0]
        require(first["role"]=="planner" and first.get("content"),uid)
        rec=dict(id=uid,first_call=first["global_number"],levels=[],original_exit=item["exit"])
        for level in (0,1):
            graph=build_schema_graph(retrieve(questions[uid],level=level,index=index))
            schema=format_schema_graph(graph).encode()
            if level==0:
                require(sha256(schema).hexdigest()==item["schemas"][0]["sha"],"schema drift "+uid)
            try:
                _parse_cot_output(first["content"],graph)
                state="valid"
            except PlanOutsideSchema:
                state="outside"
            except InvalidPlan:
                state="other"
            rec["levels"].append(dict(level=level,bytes=len(schema),state=state,
                                      tables=[x["table_name"] for x in graph["tables"]]))
            if state!="outside":
                break
        out.append(rec)
    require(len(out)==len(questions)==60,"wrong number of questions")
    triggered=[r for r in out if len(r["levels"])==2]
    stats=dict(first=Counter(r["levels"][0]["state"] for r in out),
               retry=Counter(r["levels"][1]["state"] for r in triggered),
               new_calls=0, end_to_end=None, questions=out)
    save(OUT/"plan_check.json",stats)
    print(stats["first"],stats["retry"])
    for r in triggered:
        print(r)


if __name__=="__main__":
    run()
