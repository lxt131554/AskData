"""Run serial paired comparisons on the frozen public Chinook questions."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
import platform
import re
import sqlite3
import sys
from pathlib import Path

from phase2.prepare import ROOT, P, verify, digest, FROZEN

QUESTION_HASH = {
    "dev": "9636394b85b0f396a85a1013df596807e2e32899728ede52ccb8c630df81e98e",
    "test": "2575342df5f76e08c388bd7cec6a235537138422834563f3656f18aca25fcac1",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def emit(f, item):
    f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    f.flush()
    os.fsync(f.fileno())


def rows(path):
    return list(map(json.loads, path.read_text(encoding="utf8").splitlines())) if path.exists() else []


def args_for(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", help="new run ID inside phase2/runs/")
    cli.add_argument("--provider", choices=("local", "openai", "deepseek", "dashscope"), default="local")
    cli.add_argument("--key-prompt", action="store_true", help="Read a temporary DashScope key from a non-echoing console")
    cli.add_argument("--voucher-confirmed", action="store_true", help="After the account owner confirms voucher deduction")
    cli.add_argument("--model")
    cli.add_argument("--port", type=int, default=11438)
    cli.add_argument("--split", choices=("dev","test"), default="dev")
    cli.add_argument("--groups", default="AEFGHBCDO")
    cli.add_argument("--limit", type=int, help="First N dev questions only (default 2)")
    cli.add_argument("--max-calls", type=int, help="hard ceiling for this run ID, required for cloud")
    cli.add_argument("--pilot", help="same-provider dev run ID, required for test")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args(argv)
    for name in (args.name, args.pilot or "dev"):
        if not re.fullmatch("[A-Za-z0-9_-]{1,64}", name):
            cli.error("Use a plain ID, not a path")
    if not args.groups or len(set(args.groups)) != len(args.groups) or set(args.groups)-set("ABCDEFGHO"):
        cli.error("Choose unique arms A-H and/or O")
    if args.split == "test" and (not args.pilot or args.limit is not None):
        cli.error("Test needs --pilot and always uses all 60 cases")
    if args.split == "dev" and args.limit is not None and not 1 <= args.limit <= 24:
        cli.error("Use 1..24 dev cases")
    if args.provider != "local" and not (args.model and args.max_calls):
        cli.error("Cloud needs --model and --max-calls")
    args.model = args.model or "llama3:8b"
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9:._-]{0,100}", args.model) or args.model.startswith("sk-"):
        cli.error("Invalid model ID")
    if args.max_calls is not None and args.max_calls <= 0:
        cli.error("Require positive --max-calls")
    return args


def metadata(args):
    if ROOT != Path.cwd().resolve():
        raise SystemExit("Run from AskData-main")
    snap = verify(inputs_only=True)
    from config import PROVIDERS, DB_NAME, DB_PATH
    if DB_NAME != "chinook" or Path(DB_PATH).resolve() != (ROOT/"data/chinook.db").resolve():
        raise SystemExit("Frozen public Chinook only")
    if any(k.startswith("ASKDATA_SQL_") for k in os.environ):
        raise SystemExit("Unset ASKDATA_SQL_* overrides for this protocol")
    os.environ["ASKDATA_RETRIEVER"] = "onnx"
    os.environ.pop("ASKDATA_LOCAL_MODEL", None)
    if args.provider == "local":
        os.environ.update(ASKDATA_LOCAL_MODEL=args.model, ASKDATA_LOCAL_PORT=str(args.port))
    else:
        p = PROVIDERS[args.provider]
        if not p.get("api_key") or not p["api_key"].strip():
            raise SystemExit("Missing " + p["key_env_var"])
        if any(os.environ.get(k) for k in ("OPENAI_API_BASE","OPENAI_BASE_URL","OPENAI_PROXY")):
            raise SystemExit("Remove custom endpoint overrides before cloud use")
    from phase2.pipeline import loopback, BATCH, BUDGET, TIMEOUT, CAPS
    target = {}
    if args.provider == "local":
        service = loopback()
        models = service.get("/api/tags").raise_for_status().json()["models"]
        tag = next((m for m in models if m["name"] == args.model), None)
        if not tag or not re.fullmatch("[a-f0-9]{64}", tag.get("digest","")):
            raise SystemExit("Missing local model or digest")
        target.update(ollama=service.get("/api/version").raise_for_status().json()["version"],
                      digest=tag["digest"], port=args.port, ctx=4096, seed=42, batch=BATCH,
                      transport="/api/chat", details=tag["details"])
    path = P/(args.split+".jsonl")
    if digest(path) != QUESTION_HASH[args.split]:
        raise SystemExit("Changed question projection")
    data = rows(path)
    if args.split == "dev":
        data = data[:args.limit or 2]
    code = {k:v for k,v in snap["files"].items() if k.startswith("backend/") or k in (
        "config.py","evaluation/generate.py","evaluation/common.py","evaluation/results/manifest.json")}
    for source in [ROOT/"config.py", *(ROOT/"backend").rglob("*.py"), P/"bailian.py"]:
        code[source.relative_to(ROOT).as_posix()] = digest(source)
    for item in ("phase2/prepare.py", "phase2/bench.py","phase2/pipeline.py","phase2/original.py",
                 ".models/embed/model.onnx",".models/embed/tokenizer.json",
                 ".models/rerank/model.onnx",".models/rerank/tokenizer.json"):
        code[item] = digest(ROOT/item)
    packages = {p:version(p) for p in ("langchain-core","langchain-openai","openai","httpx","numpy",
                "onnxruntime","sqlglot","tokenizers","rank-bm25","pydantic","tenacity")}
    meta = dict(split=args.split, groups=args.groups, ids=[q["id"] for q in data],
        pilot=args.pilot, provider=args.provider, model=args.model, target=target, frozen=FROZEN,
        db=snap["files"]["data/chinook.db"], projection=digest(path), retriever="onnx",
        python=platform.python_version(), os=platform.platform(), sqlite=sqlite3.sqlite_version,
        packages=packages, sources=code, version=sha256(json.dumps(code,sort_keys=True).encode()).hexdigest(),
        max_calls=args.max_calls, temperature=0, caps=CAPS, timeout_s=TIMEOUT,
        H=BUDGET, G=dict(max_calls=32,max_tokens=200000,timeout_s=1800), rotation="left_by_question",
        fallback=None, SDK_retries=0, H_transport_retries=1, test_status="known_regression")
    return meta, data


def check_pilot(meta):
    pilot = P/"runs"/meta["pilot"]
    config = json.loads((pilot/"run.json").read_text(encoding="utf8"))
    keys = ("provider","model","target","version","db","temperature","caps","timeout_s","packages")
    if config["split"]!="dev" or any(config[k] != meta[k] for k in keys):
        raise SystemExit("Pilot must use identical inference code and target")
    log = rows(pilot/"raw.jsonl")
    if not any(c.get("content") for r in log for c in r["calls"]):
        raise SystemExit("No successful model response in dev run")


class Quota:
    def __init__(self, path, cap):
        self.path, self.cap = path, cap
        self.used = len(rows(path))
        self.active = None

    def full(self):
        return self.cap is not None and self.used >= self.cap

    def reserve(self):
        if self.full():
            raise RuntimeError("run_call_cap")
        self.used += 1
        with self.path.open("a", encoding="utf8") as f:
            emit(f, dict(number=self.used, utc=now(), key=self.active))


def run(args):
    if args.provider == "dashscope":
        from phase2.bailian import launch
        return launch(args)
    meta, data = metadata(args)
    if args.split == "test":
        check_pilot(meta)
    folder = P/"runs"/args.name
    path, log = folder/"run.json", folder/"raw.jsonl"
    if args.resume:
        old = json.loads(path.read_text(encoding="utf8"))
        old.pop("started_utc")
        if old != meta:
            raise SystemExit("Configuration change, use a fresh ID")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        with path.open("x", encoding="utf8") as f:
            emit(f,dict(meta,started_utc=now()))
    from phase2.pipeline import Request
    from backend.retrieval.local_index import get_local_index
    # Concurrent writers must not duplicate calls or exceed the per-run cap.
    lock = folder/"active.lock"
    with lock.open("x", encoding="ascii") as f:
        f.write(str(os.getpid()))
    try:
        quota = Quota(folder/"dispatch.jsonl", args.max_calls)
        past = rows(log)
        seen = {(r["id"],r["group"]) for r in past}
        if len(seen)!=len(past) or any(i not in meta["ids"] or g not in args.groups for i,g in seen):
            raise SystemExit("Duplicate or unknown rows in run")
        index = get_local_index()
        with log.open("a", encoding="utf8") as f:
            for pos, item in enumerate(data):
                offset = pos % len(args.groups)
                for group in args.groups[offset:]+args.groups[:offset]:
                    key = (item["id"], group)
                    if key in seen:
                        continue
                    if quota.full() or (folder/"PAUSE").exists():
                        print("Paused before",key,flush=True)
                        return
                    quota.active = key
                    t = now()
                    r = Request((args.provider,args.model),group,index,quota.reserve).measure(item["question"])
                    emit(f, dict(r, id=item["id"], start=t, end=now(), version=meta["version"]))
                    print(item["id"],group,r["exit"],len(r["calls"]),r["ms"],flush=True)
                    if args.provider != "local" and any(c.get("http_status") in (400,401,403,404,429)
                                                        for c in r["calls"]):
                        print("Paused on provider error. Review endpoint and quota.",flush=True)
                        return
        print("Complete",len(data)*len(args.groups),"rows",quota.used,"dispatches")
    finally:
        lock.unlink()


if __name__ == "__main__":
    run(args_for(sys.argv[1:]))

