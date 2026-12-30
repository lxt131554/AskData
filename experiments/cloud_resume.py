"""Audited resume points. Preserve incomplete dispatches and charge reservations in full."""
import getpass
from hashlib import sha256
import json
import os
import sys
from phase2 import bailian as b
from phase2.bench import args_for, metadata, rows, now

CORE = b.CLOUD/"core_01"
MARKER = CORE/"interruption.json"
PREFIXES = {
    "raw": (507802, "b7a182b44f910011e32a4997854be454aa11450201f49260595279f81738fa1f"),
    "dispatch": (40050, "7e086a3466476febf3bcef89f41ae9b92f5f8a4b8a5f234bc8282ff6d02952ad"),
    "ledger": (192316, "a818c5a1bd9fdd51ee0f00a46852743d801bde5159ddac8263069308e5498829")
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def review():
    require(b.digest(CORE/"run.json") == "88be3ebea2ae27990c52e997c9de04080974436eef323abe09e9f7208ceb6c73",
            "Run changed")
    data = dict(reason="process interrupted before T047/H was committed; retain all reservations",
                lost_key=["T047","H"], completed_before=185)
    for name,(length,sha) in PREFIXES.items():
        p = (b.CLOUD if name=="ledger" else CORE)/(name+".jsonl")
        require(sha256(p.read_bytes()[:length]).hexdigest()==sha, name+" prefix")
        data[name+"_bytes"], data[name+"_sha256"] = length,sha
    dispatched = rows(CORE/"dispatch.jsonl")
    raw = rows(CORE/"raw.jsonl")
    orphan = dispatched[375:387]
    require(len(orphan)==12 and all(d["key"]==data["lost_key"] for d in orphan),"bad orphan")
    data["orphan_dispatches"] = orphan
    ledger = rows(b.CLOUD/"ledger.jsonl")
    charges = b.totals(ledger)
    require(len(dispatched)+9==charges["calls"], "unexpected new dispatch")
    expected = [((r["id"],r["group"]),c["global_number"]) for r in raw for c in r["calls"]]
    require([(tuple(d["key"]),d["global_number"]) for d in dispatched[:375]+dispatched[387:]]==expected,
            "missing completed request")
    require([d["global_number"] for d in dispatched]==list(range(10,charges["calls"]+1)), "gap")
    pending = {e["n"]:e for e in ledger}
    unknown = [n for n,e in pending.items() if e["event"]=="reserve"]
    require(unknown==([396,399] if charges["calls"]>=399 else [396]), "unreviewed pending call")
    if 399 in unknown:
        require(raw[185]["exit"]=="model_error" and raw[185]["calls"][-1]["global_number"]==399
                and raw[185]["calls"][-1]["error"]=="OpenAIConnectionError", "review T047/H")
    require(charges["micro_cny"]<=b.TOTAL and charges["calls"]<=b.CALLS,
            "review ledger before continuing")
    if MARKER.exists():
        require(json.loads(MARKER.read_text(encoding="utf8"))==data, "marker changed")
    else:
        require(len(dispatched)==387 and len(raw)==185, "checkpoint changed")
        with MARKER.open("x",encoding="utf8") as out:
            json.dump(data,out,indent=2)
            out.write("\n")
    print("Retaining 12 interrupted calls.", charges, flush=True)
    return raw


def review_bfs():
    folder = b.CLOUD/"bfs_01"
    require(b.digest(folder/"run.json")=="874153a9e1edbaf7cb2c8428777f13433482e87a0659dd1f7fac301f3c379937",
            "BFS config changed")
    prefixes={
        "ledger": (265678,"39ceeec67c33091935eda1fffc2f491f525cf349fbb165d21a397d7ddf5ee291"),
        "dispatch": (4111,"efffe4aeb26d3e1cab6e811272a726324320ee8a6633cf558f0a9c36357578c5"),
        "raw": (58084,"b3e49c1f980e2f1ed229fe309a6972a02eac96f907ef921cc496f82aab99ed88")}
    data=dict(reason="T040/D interrupted before response. One replacement only, no change to shared limits.",
              lost_key=["T040","D"],completed_before=39,original_batch_cap=60,recovery_batch_cap=61)
    for name,(length,sha) in prefixes.items():
        p=(b.CLOUD if name=="ledger" else folder)/(name+".jsonl")
        require(sha256(p.read_bytes()[:length]).hexdigest()==sha, name+" prefix")
        data[name+"_bytes"],data[name+"_sha256"]=length,sha
    sent=rows(folder/"dispatch.jsonl")
    past=rows(folder/"raw.jsonl")
    ledger=rows(b.CLOUD/"ledger.jsonl")
    usage=b.totals(ledger)
    require(len(sent)+508==usage["calls"] and len(sent)==len(past)+1 and usage["unknown"]==3,
            "review new interruptions")
    require([x["global_number"] for x in sent]==list(range(509,usage["calls"]+1)),"gap")
    require([(r["id"],r["group"],c["global_number"]) for r in past for c in r["calls"]]==
            [(*d["key"],d["global_number"]) for d in sent[:39]+sent[40:]],"misaligned")
    data["orphan_dispatches"]=sent[39:40]
    marker=folder/"interruption.json"
    if marker.exists():
        require(json.loads(marker.read_text(encoding="utf8"))==data, "marker changed")
    else:
        require(len(sent)==40,"unreviewed dispatch")
        with marker.open("x",encoding="utf8") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
    print("Retaining interruption #548",usage,flush=True)
    return past


def main():
    bfs=sys.argv[1:]==["--bfs"]
    require(bfs or not sys.argv[1:], "unsupported arguments")
    folder=b.CLOUD/"bfs_01" if bfs else CORE
    mode_args="bfs_01 --groups D --max-calls 60" if bfs else "core_01 --groups AEFH --max-calls 648"
    args=args_for((mode_args+" --split test --pilot roles_01 --provider dashscope --model deepseek-v4-pro --voucher-confirmed --resume").split())
    mode=b.stage(args)
    os.environ.update(ASKDATA_PROVIDER="dashscope", LANGCHAIN_TRACING_V2="false",
                      LANGSMITH_TRACING="false", LANGCHAIN_TRACING="false", OPENAI_LOG="error")
    os.environ.update({k:"0" for k in b.SWITCHES})
    if not sys.stdin.isatty() or sys.stdin is not sys.__stdin__:
        raise SystemExit("Requires a non-echoing terminal")
    os.environ["DASHSCOPE_API_KEY"]=getpass.getpass("DashScope temporary key: ").strip()
    from config import PROVIDERS
    require(PROVIDERS["dashscope"]["base_url"]==b.BASE,"wrong endpoint")
    meta, data = metadata(args)
    meta.update(stage=mode, switches={k:os.environ[k] for k in b.SWITCHES},
                target=dict(url=b.BASE, enable_thinking=False, stream=False),
                budget=dict(micro_cny=b.TOTAL,pilot_micro_cny=b.PILOT,calls=b.CALLS,tokens=b.TOKENS,
                            micro_cny_per_token=b.RATES, source="https://help.aliyun.com/zh/model-studio/model-pricing"))
    old = json.loads((folder/"run.json").read_text(encoding="utf8"))
    del old["started_utc"]
    require(json.loads(json.dumps(meta))==old,"run configuration drift")
    from backend.retrieval.local_index import get_local_index
    from phase2.pipeline import Request
    with b.exclusive(b.CLOUD/"active.lock"):
        b.prerequisites(mode,meta,b.CLOUD)
        past=review_bfs() if bfs else review()
        wallet=b.Wallet(folder,False,args.max_calls+int(bfs))
        schedule=[]
        for n,item in enumerate(data):
            off=n%len(args.groups)
            for group in args.groups[off:]+args.groups[:off]:
                schedule.append((item["id"],group,item["question"]))
        require([(r["id"],r["group"]) for r in past]==[s[:2] for s in schedule[:len(past)]],"order")
        index=get_local_index()
        for uid,group,question in schedule[len(past):]:
            if wallet.used>=wallet.batch_limit or (folder/"PAUSE").exists():
                return
            wallet.active=(uid,group)
            start=now()
            result=Request(("dashscope",b.MODEL),group,index,wallet).measure(question)
            if wallet.stop and not result["calls"]:
                raise SystemExit(wallet.stop)
            b.append(folder/"raw.jsonl",dict(result,id=uid,start=start,end=now(),version=meta["version"]))
            print(uid, group,result["exit"],len(result["calls"]),wallet.stop,flush=True)
            if wallet.stop:
                break
        print("Cumulative reserves and usage",b.totals(rows(wallet.ledger)))


if __name__=="__main__":
    main()
