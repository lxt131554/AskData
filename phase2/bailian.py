"""P0 protocol with DashScope transport. One durable budget across all run IDs."""
from contextlib import contextmanager
from pathlib import Path
import getpass
import json
import os
import sys

from phase2.bench import emit, metadata, now, rows
from phase2.prepare import ROOT, P, digest

CLOUD = ROOT / "evidence" / "dashscope"
MODEL = "deepseek-v4-pro"
BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
# Integers in micro-yuan. No discount assumed, including cached input.
RATES = (12, 24)
PILOT = 1_000_000
TOTAL = 20_000_000
CALLS = 650
TOKENS = 1_660_000
SWITCHES = ("ASKDATA_RESULT_CHECKS", "ASKDATA_TABLE_ANSWER", "ASKDATA_QUESTION_PLAN",
            "ASKDATA_PLAN_WIDEN", "ASKDATA_JUDGE_EVIDENCE")


def cost(i, o):
    return i * RATES[0] + o * RATES[1]


def append(path, row):
    with path.open("a", encoding="utf8") as out:
        emit(out, row)


def totals(records):
    # Crash, timeout or missing usage never refunds a reservation.
    pending = {}
    for event in records:
        num = event["n"]
        if event["event"] == "reserve" and num == len(pending) + 1:
            pending[num] = event
        elif (event["event"] == "settle" and num in pending and
              pending[num]["event"] == "reserve" and event["batch"] == pending[num]["batch"]):
            pending[num] = event
        else:
            raise ValueError("Broken shared budget ledger")
    values = list(pending.values())
    return dict(calls=len(values), tokens=sum(x["tokens"] for x in values),
                micro_cny=sum(x["micro_cny"] for x in values),
                pilot_micro_cny=sum(x["micro_cny"] for x in values if x["pilot"]),
                unknown=sum(x["event"] == "reserve" for x in values))


class Wallet:
    def __init__(self, folder, pilot, batch_limit):
        self.folder = folder
        self.ledger = folder.parent / "ledger.jsonl"
        self.batch = folder.name
        self.pilot = pilot
        self.batch_limit = batch_limit
        self.active = None
        self.pending = None
        self.stop = None
        self.used = len(rows(folder / "dispatch.jsonl"))

    def __call__(self, call):
        current = totals(rows(self.ledger))
        # Only text chat, one user message, no tools. Reserve UTF-8 bytes plus
        # generous template overhead and the entire permitted output.
        i, o = call["prompt_bytes"] + 1024, call["limit"]
        amount = cost(i, o)
        if (self.stop or self.used >= self.batch_limit or current["calls"] >= CALLS
                or current["tokens"] + i + o > TOKENS or current["micro_cny"] + amount > TOTAL
                or (self.pilot and current["pilot_micro_cny"] + amount > PILOT)):
            self.stop = self.stop or "budget_exhausted"
            raise RuntimeError(self.stop)
        self.pending = dict(event="reserve", batch=self.batch, pilot=self.pilot,
                            n=current["calls"] + 1, utc=now(), key=self.active,
                            role=call["role"], tokens=i+o, input_bound=i, output_bound=o,
                            micro_cny=amount)
        append(self.ledger, self.pending)
        self.used += 1
        append(self.folder / "dispatch.jsonl", dict(number=self.used, key=self.active,
               global_number=self.pending["n"], utc=self.pending["utc"]))
        call["global_number"] = self.pending["n"]

    def settle(self, call):
        bound, self.pending = self.pending, None
        i, o = call["input_tokens"], call["output_tokens"]
        if not all(type(x) is int and x >= 0 for x in (i, o)) or i == 0:
            call.update(micro_cny=None, reserved_micro_cny=bound["micro_cny"])
            self.stop = "missing_usage"
            return
        call["micro_cny"] = cost(i, o)
        append(self.ledger, {**bound, "event":"settle", "utc":now(), "tokens":i+o,
               "input":i, "output":o, "micro_cny":cost(i,o)})
        if (i > bound["input_bound"] or o > bound["output_bound"] or
                call.get("model") != MODEL or call.get("reasoning_tokens") or
                call.get("finish") != "stop"):
            self.stop = "check_response_protocol"


@contextmanager
def exclusive(path):
    with path.open("x", encoding="ascii") as f:
        f.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink()


def stage(args):
    if args.provider != "dashscope" or args.model != MODEL or not (0 < args.max_calls <= CALLS):
        raise SystemExit("Only DashScope deepseek-v4-pro within the global limit")
    if args.split == "dev" and args.groups == "A" and args.limit == 2 and args.max_calls == 2:
        return "pilot"
    if not args.voucher_confirmed:
        raise SystemExit("Voucher confirmation required after the two A development questions")
    if args.split == "dev" and args.limit == 1 and args.groups in ("EFH", "EFGH"):
        return "roles"
    if args.split == "test" and args.groups in ("AEFH","D"):
        return "core" if args.groups == "AEFH" else "bfs"
    raise SystemExit("Unexpected experiment stage")


def prerequisites(mode, spec, folder):
    if mode == "pilot":
        return
    requirements = ["pilot"] + (["roles"] if mode in ("core","bfs") else [])
    if mode == "bfs":
        requirements.append("core")
    for need in requirements:
        ready = False
        for path in folder.glob("*/run.json"):
            other = json.loads(path.read_text(encoding="utf8"))
            if other.get("stage") != need or other["version"] != spec["version"]:
                continue
            if need == "roles" and path.parent.name != spec["pilot"]:
                continue
            if any(other[k] != spec[k] for k in ("provider","target","model","temperature","caps",
                                                  "packages","db","sqlite","timeout_s","switches")):
                continue
            results = rows(path.parent / "raw.jsonl")
            expected = {(i,g) for i in other["ids"] for g in other["groups"]}
            if len(results) != len(expected) or {(r["id"],r["group"]) for r in results} != expected:
                continue
            calls = [c for r in results for c in r["calls"]]
            if not calls or any(r["version"] != other["version"] for r in results):
                continue
            if need != "core":
                if not all(r["success"] for r in results) or not all(
                        c.get("finish")=="stop" and c.get("model")==MODEL and c.get("content")
                        and c.get("input_tokens") and c.get("output_tokens") and not c.get("reasoning_tokens")
                        for c in calls):
                    continue
                if need=="roles" and not {"planner","coder","validator","summarizer"} <= {c["role"] for c in calls}:
                    continue
            ready = True
        if not ready:
            raise SystemExit("Missing complete, compatible prerequisite: " + need)


def launch(args):
    mode = stage(args)
    # Disable remote observability and avoid bootstrap with a different provider.
    os.environ.update(ASKDATA_PROVIDER="dashscope", LANGCHAIN_TRACING_V2="false",
                      LANGSMITH_TRACING="false", LANGCHAIN_TRACING="false", OPENAI_LOG="error")
    os.environ.update({k:"0" for k in SWITCHES})
    if args.key_prompt:
        if not sys.stdin.isatty() or sys.stdin is not sys.__stdin__:
            raise SystemExit("Use a real non-echoing console")
        os.environ["DASHSCOPE_API_KEY"] = getpass.getpass("DashScope temporary key: ").strip()
    from config import PROVIDERS
    if PROVIDERS["dashscope"]["base_url"] != BASE:
        raise SystemExit("Unexpected endpoint")
    meta, data = metadata(args)
    meta.update(stage=mode, switches={k:os.environ[k] for k in SWITCHES},
                target=dict(url=BASE, enable_thinking=False, stream=False),
                budget=dict(micro_cny=TOTAL, pilot_micro_cny=PILOT, calls=CALLS, tokens=TOKENS,
                            micro_cny_per_token=RATES, source="https://help.aliyun.com/zh/model-studio/model-pricing"))
    expected = json.loads((P/"runs/local8/run.json").read_text(encoding="utf8"))["sources"]
    if any(meta["sources"][k] != v for k,v in expected.items() if k.startswith(".models/")):
        raise SystemExit("Unexpected retrieval assets")
    from backend.retrieval.local_index import get_local_index
    from phase2.pipeline import Request
    CLOUD.mkdir(parents=True, exist_ok=True)
    with exclusive(CLOUD/"active.lock"):
        prerequisites(mode,meta,CLOUD)
        folder = CLOUD/args.name
        path, raw = folder/"run.json", folder/"raw.jsonl"
        if args.resume:
            old = json.loads(path.read_text(encoding="utf8"))
            del old["started_utc"]
            if old != json.loads(json.dumps(meta)):
                raise SystemExit("Run configuration changed")
        else:
            folder.mkdir()
            append(path,dict(meta,started_utc=now()))
        wallet = Wallet(folder, mode=="pilot", args.max_calls)
        past = rows(raw)
        seen = {(r["id"], r["group"]) for r in past}
        if len(seen)!=len(past) or wallet.used != sum(len(r["calls"]) for r in past):
            raise SystemExit("Review interrupted batch before resuming")
        index = None if mode == "pilot" else get_local_index()
        for pos, item in enumerate(data):
            off = pos%len(args.groups)
            for group in args.groups[off:]+args.groups[:off]:
                key = item["id"], group
                if key in seen:
                    continue
                if wallet.used >= args.max_calls or (folder/"PAUSE").exists():
                    return
                wallet.active = key
                start = now()
                result = Request(("dashscope",MODEL),group,index,wallet).measure(item["question"])
                if wallet.stop and not result["calls"]:
                    print("Paused before dispatch", wallet.stop)
                    return
                append(raw,dict(result,id=item["id"],start=start,end=now(),version=meta["version"]))
                print(item["id"],group,result["exit"],len(result["calls"]),wallet.stop,flush=True)
                if wallet.stop or (mode in ("pilot","roles") and not result["success"]):
                    break
            else:
                continue
            break
        print("Cumulative reserves and usage",totals(rows(wallet.ledger)))
