"""Paired ONNX retrieval ablations, no SQL labels used to choose candidates."""
import argparse
import time
from statistics import mean
from backend.retrieval.local_index import get_local_index
from backend.retrieval.search import retrieve
from backend.retrieval.hybrid_retriever import keyword_search, rrf_fusion, get_recall_top_k, get_rerank_top_k
from backend.retrieval.keyword_extractor import extract_keywords
from backend.cot.schema_graph import build_schema_graph
from evaluation.common import save, cases, p95


def score(case, hits, expand):
    graph = build_schema_graph(hits, expand=expand)
    tables = {x["table_name"] for x in graph["tables"]}
    fields = {f"{h['table_name']}.{h['field_name']}" for h in hits}
    edges = {(r["from_table"], r["to_table"]) for r in graph["relations"]}
    gold = set(case["tables"])
    needed = set(case["columns"])
    expected_edges = set(map(tuple, case["edges"]))
    return {
        "id": case["id"], "k": len(hits),
        "table_recall": len(tables & gold) / len(gold),
        "table_precision": len(tables & gold) / max(1, len(tables)),
        "column_recall": len(fields & needed) / max(1, len(needed)),
        "all_tables": int(gold <= tables),
        "all_edges": int(expected_edges <= edges) if len(gold) > 1 else None,
        "schema_bytes": graph["schema_bytes"], "added": graph["bridge_tables"],
        "fields": [h["field_id"] for h in hits], "missing": sorted(gold-tables),
    }


def aggregate(records):
    report = {}
    for key in ("table_recall", "table_precision", "column_recall", "k", "schema_bytes"):
        report[key] = round(mean(r[key] for r in records), 6)
    for key in ("all_edges", "all_tables"):
        values = [r[key] for r in records if r[key] is not None]
        report[key] = [sum(values), len(values)]
    if "ms" in records[0]:
        report["p95_ms"] = p95([r["ms"] for r in records])
        report["mean_ms"] = round(mean(r["ms"] for r in records), 2)
        report["mean_candidates"] = round(mean(r["candidates"] for r in records), 2)
    return report


def run(split):
    index = get_local_index()
    data = cases(split)
    retrieve("warm up",index=index)
    log = {}
    for no, case in enumerate(data):
        q = case["question"]
        words = extract_keywords(q)
        n = len(words)
        k, keep = get_recall_top_k(n), get_rerank_top_k(n)
        bm = keyword_search(words,k,index=index.bm25)
        vec = index.vector_search(q,k)
        for name, hits in [("bm25",rrf_fusion(bm,[])),("vector",vec),("rrf",rrf_fusion(bm,vec))]:
            log.setdefault(name,[]).append(score(case, hits[:keep], False))
        # Force one/two retrieval-fault signals for EVERY question. No oracle trigger.
        variants = [("base",0,True,False), ("old_retry",1,False,False),
                    ("wider",1,True,False), ("wider2",2,True,False), ("rewrite",2,True,True)]
        for name, level, widen, rewrite in variants[no%5:] + variants[:no%5]:
            stats = {}
            start = time.perf_counter()
            hits = retrieve(q, level, index=index, widen_routes=widen, rewrite=rewrite, stats=stats)
            ms = round((time.perf_counter() - start)*1000,2)
            log.setdefault(name,[]).append({**score(case,hits,False), **stats, "ms": ms})
            if name in ("base","wider","rewrite"):
                log.setdefault(name+"_bfs",[]).append(score(case,hits,True))
        if no % 5 == 0:
            print(case["id"],flush=True)
    subsets = {"all": data, "multihop": [c for c in data if len(c["tables"])>=3]}
    summary = {group:{name: aggregate([r for r in rows if r["id"] in {c["id"] for c in subset}])
                      for name, rows in log.items()} for group,subset in subsets.items()}
    save(f"retrieval_{split}_details.json",log)
    save(f"retrieval_{split}.json",summary)
    print(summary["all"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--split",choices=["dev","test"],default="test")
    run(cli.parse_args().split)
