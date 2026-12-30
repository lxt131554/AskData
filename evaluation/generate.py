"""Controlled local one-call SQL probe. Same question/model/prompt, vary graph only."""
import argparse
import json
import os
import time
from pathlib import Path
from collections import Counter
from statistics import mean
import httpx

from backend.cot.schema_graph import build_schema_graph, format_schema_graph
from backend.retrieval.search import retrieve
from backend.sql.sql_generator import _clean_sql
from backend.sql.policy import SQLPolicyError
from backend.sql.sql_executor import execute_sql
from evaluation.common import OUT, cases, save, matches, p95

PROMPT = """Use the schema below. Answer the question with ONE SQLite SELECT query.
Do not invent columns. Join on the listed foreign keys. Return only the requested columns in order.
Return SQL only. Do not include markdown, explanation or comments.
{schema}
Question: {question}
SQL:"""


def generate(client, prompt, model):
    response = client.post("/api/generate", json={
        "model": model, "prompt": prompt, "stream": False,
        "options": {"temperature": 0, "seed": 42, "num_predict": 320, "num_ctx": 4096,
                    "stop": ["\n\nExplanation:", "\n\nThis query"]}})
    response.raise_for_status()
    output = response.json()
    return output["response"], output["prompt_eval_count"], output["eval_count"]


def measure(case, graph, client, model):
    prompt = PROMPT.format(schema=format_schema_graph(graph), question=case["question"])
    start = time.monotonic()
    text, inputs, outputs = generate(client, prompt, model)
    try:
        sql = _clean_sql(text)
        result = execute_sql(sql)
    except SQLPolicyError:
        result = dict(success=False, error_code="sql_policy", sql="")
    return dict(id=case["id"], correct=matches(case, result), executed=result["success"],
                code=result.get("error_code"), sql=result["sql"], input_tokens=inputs,
                output_tokens=outputs, ms=round(1000 * (time.monotonic() - start), 2),
                bridge=graph["bridge_tables"], tables=[t["table_name"] for t in graph["tables"]])


def summarize(rows):
    return dict(n=len(rows), executed=sum(r["executed"] for r in rows),
                correct=sum(r["correct"] for r in rows),
                errors=dict(Counter(r["code"] for r in rows if r["code"])),
                mean_tokens=round(mean(r["input_tokens"]+r["output_tokens"] for r in rows), 2),
                p95_ms=p95([r["ms"] for r in rows]))


def run(split, resume):
    tag = os.getenv("ASKDATA_LOCAL_MODEL", "gemma3:1b")
    if tag not in ("gemma3:1b", "llama3:8b") or os.getenv("ASKDATA_RETRIEVER") != "onnx":
        raise SystemExit("Select gemma3:1b or llama3:8b locally and ASKDATA_RETRIEVER=onnx.")
    data = cases(split)
    OUT.mkdir(exist_ok=True)
    name = f"generation_{split}" + ("_llama3" if tag == "llama3:8b" else "")
    logfile = OUT / (name + ".jsonl")
    results = {}
    if resume and logfile.exists():
        for r in map(json.loads, logfile.read_text(encoding="utf8").splitlines()):
            results[r["id"]] = r
    port = int(os.getenv("ASKDATA_LOCAL_PORT", "11435"))
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=120) as client:
        version = client.get("/api/version").json()
        models = client.get("/api/tags").json()["models"]
        model = next(m for m in models if m["name"] == tag)
        print(version, model["digest"], flush=True)
        generate(client, "SELECT 1", tag)
        with logfile.open("a" if resume else "w", encoding="utf8") as log:
            for i, case in enumerate(data):
                if case["id"] in results:
                    continue
                hits = retrieve(case["question"])
                record = {"id": case["id"], "seeds": [f["field_id"] for f in hits]}
                graphs = {k: build_schema_graph(hits, expand=(k == "bfs")) for k in ("base", "bfs")}
                for k in (["base", "bfs"] if i % 2 == 0 else ["bfs", "base"]):
                    record[k] = measure(case, graphs[k], client, tag)
                results[case["id"]] = record
                print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
                print(record["id"], [(k, record[k]["correct"], record[k]["ms"]) for k in ("base","bfs")], flush=True)
    report = dict(version=version, model=model["digest"], split=split, retriever=os.getenv("ASKDATA_RETRIEVER","chroma"))
    for label, subset in [("all",data), ("join",[c for c in data if len(c["tables"])>1]),
                          ("multihop",[c for c in data if len(c["tables"])>=3]),
                          ("changed",[c for c in data if results[c["id"]]["bfs"]["bridge"]])]:
        report[label] = {k: summarize([results[c["id"]][k] for c in subset]) for k in ("base","bfs")} if subset else {}
    for k in ("base","bfs"):
        report[k + "_only_correct"] = [r["id"] for r in results.values()
                                       if r[k]["correct"] and r["base"]["correct"] != r["bfs"]["correct"]]
    save(name+".json",report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev","test"],default="test")
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    run(args.split, args.resume)
