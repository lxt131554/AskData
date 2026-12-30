"""Real local planner, coder, validator and summarizer. No remote model route."""
import argparse
from collections import Counter
import json
import os
from statistics import mean
import httpx
from backend.validation.full_repair import run_with_validation
from evaluation.common import cases, matches, OUT, save, p95


def summarize(rows):
    retried = [r for r in rows if r["retry_sql"]]
    accepted = [r for r in rows if r["accepted"]]
    return dict(
        n=len(rows), exits=dict(Counter(r["exit"] for r in rows)),
        any_executed=sum(r["executed"] for r in rows),
        accepted=len(accepted), accepted_truncated=sum(r["truncated"] for r in accepted),
        correct=sum(r["correct"] for r in rows),
        accepted_not_matching=sum(not r["correct"] for r in accepted),
        repaired_correct_of_retried=[sum(r["correct"] for r in retried), len(retried)],
        calls=sum(r["metrics"]["calls"] for r in rows),
        mean_calls=round(mean(r["metrics"]["calls"] for r in rows), 3),
        mean_tokens=round(mean(r["metrics"]["tokens"] for r in rows), 2),
        estimated_tokens=sum(r["metrics"]["estimated_tokens"] for r in rows),
        p95_seconds=p95([r["metrics"]["elapsed_s"] for r in rows]),
    )


def run(split, resume=False):
    tag = os.getenv("ASKDATA_LOCAL_MODEL")
    if tag not in ("gemma3:1b", "llama3:8b") or os.getenv("ASKDATA_RETRIEVER") != "onnx":
        raise SystemExit("Select gemma3:1b or llama3:8b locally and ASKDATA_RETRIEVER=onnx.")
    port = int(os.getenv("ASKDATA_LOCAL_PORT", "11435"))
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
        model = next(m for m in client.get("/api/tags").json()["models"] if m["name"] == tag)
        version = client.get("/api/version").json()
    data = cases(split)
    OUT.mkdir(exist_ok=True)
    name = f"agent_{split}" + ("_llama3" if tag == "llama3:8b" else "")
    logfile = OUT / f"{name}.jsonl"
    done = {}
    if resume and logfile.exists():
        done = {r["id"]: r for r in map(json.loads, logfile.read_text(encoding="utf8").splitlines())}
        if any(r["digest"] != model["digest"] for r in done.values()):
            raise ValueError("Model changed, rerun without --resume")
    with logfile.open("a" if resume else "w", encoding="utf8") as log:
        for case in data:
            if case["id"] in done:
                continue
            reply = run_with_validation(case["question"], verbose=False)
            result = reply.get("result") or {}
            metrics = reply["metrics"]
            stages = [s for s in reply["trace"] if s["stage"] == "sql"]
            record = dict(
                id=case["id"], digest=model["digest"], exit=reply["exit_reason"],
                accepted=reply["success"], correct=reply["success"] and matches(case, result),
                executed=any("executed" in s.get("outcomes", []) for s in stages),
                truncated=bool(result.get("truncated")), sql=result.get("sql"), plan=reply.get("cot"),
                metrics=metrics, trace=reply["trace"], retry_sql=metrics["sql_generations"] > 1,
                callbacks=[h["callback_module"] for h in reply["repair_history"]],
            )
            done[case["id"]] = record
            print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
            print(record["id"], record["exit"], record["correct"], metrics["elapsed_s"], flush=True)
    report = dict(version=version, model=model["digest"], split=split, retriever="onnx")
    for group, minimum in [("all", 1), ("join", 2), ("multihop", 3)]:
        rows = [done[c["id"]] for c in data if len(c["tables"]) >= minimum]
        report[group] = summarize(rows)
    save(f"{name}.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.split, args.resume)

