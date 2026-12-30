"""Dry by default. One fixed pair of live ledgers, no automatic next stage."""
import argparse
import json
import platform
from importlib.metadata import version
import sqlite3
import time
from backend.paired import ROOT,Settings,DBS,canonical,digest,CAPS
from backend.service import public_response
from backend.retrieval.local_index import MODEL_DIR
from v21.search import Business,PairedService
from v21.transport import model_spec,Adapter,live_session,mock_session,TARGET
from v21.wallet import Wallet,Stop,exclusive,caps,RATES,SLOTS,IN_MAX,OUT_MAX

BASE=ROOT/"evidence/p21"
INPUT=ROOT/"v21/dev-v2/inputs"
HASHES={"sales":"3eb72052afaca0c657337d36282752ec7252f4234c9f31dbf79695d965218661",
        "stock":"437af79e94db9d349c93f90ecdbb6d29c41feff8b42738dd3145dd1ef15505d7"}
PILOT=("sales-01","stock-02")


def questions(stage):
    qs=[]
    for name,sha in HASHES.items():
        raw=(INPUT/(name+".jsonl")).read_bytes()
        if digest(raw)!=sha:
            raise Stop("changed_projection")
        for line in raw.splitlines():
            item=json.loads(line)
            if set(item)!={"id","question"} or not item["id"].startswith(name+"-"):
                raise Stop("invalid_projection")
            if stage=="full" or item["id"] in PILOT:
                qs.append(item)
    if len(qs)!={"pilot":2,"full":36}[stage]:
        raise Stop("dataset_mismatch")
    return qs


def schedule(stage):
    return [(q,a) for i,q in enumerate(questions(stage)) for a in ("AEH","EHA","HAE")[i%3]]


def config(name,arm):
    full=arm=="H"
    return Settings(name,arm,full,full,full,max_calls=SLOTS[arm])


def code_hashes():
    paths=[ROOT/"config.py",ROOT/"paired/score.py",ROOT/"paired/freeze.json",
           *sorted((ROOT/"backend").rglob("*.py")),*sorted((ROOT/"v21").glob("*.py"))]
    return {p.relative_to(ROOT).as_posix():digest(p.read_bytes()) for p in paths}


def prepare(stage,mode):
    if mode not in ("dry","live"):
        raise Stop("bad_mode")
    files=code_hashes()
    weights={f.relative_to(MODEL_DIR).as_posix():digest(f.read_bytes()) for f in MODEL_DIR.glob("*/*")
             if f.name in ("model.onnx","tokenizer.json")}
    if weights!=json.loads((ROOT/"evidence/p2/sales_A/run.json").read_bytes())["weights"]:
        raise Stop("weight_drift")
    cats={name:Business(name) for name in HASHES}
    db={}
    for name,c in cats.items():
        if name!=c.name or c.path!=(ROOT/"paired/dev-v1/inputs"/(name+".db")):
            raise Stop("database_mismatch")
        db[name]=dict(database=DBS[name],index=c.index_sha,schema=c.schema_sha,
                      permissions=c.permissions,projection=HASHES[name])
    from hashlib import sha256
    from paired.score import check_freeze
    check_freeze()
    inputs=[ROOT/"paired/freeze.json",*sorted((ROOT/"v21/dev-v2/labels").glob("*.json"))]
    frozen={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in inputs}
    if frozen!=json.loads((ROOT/"v21/dev-v2/frozen.json").read_bytes()):
        raise Stop("diagnostic_drift")
    spec=dict(frozen=frozen,protocol="P2.1",mode=mode,stage=stage,model=model_spec(),limits=caps(stage),
        price_micro=list(RATES),slots=SLOTS,tier=[IN_MAX,OUT_MAX],databases=db,
        weights=weights,files=files,source_sha=digest(canonical(files)),
        python=platform.python_version(),sqlite=sqlite3.sqlite_version,
        packages={k:version(k) for k in ("numpy","onnxruntime","rank-bm25","tokenizers",
                "langchain-core","sqlglot","httpx","tenacity","pydantic")},
        order=[q["id"]+"/"+g for q,g in schedule(stage)],effective={})
    for name,c in cats.items():
        for g in "AEH":
            s=config(name,g)
            actual=PairedService(c,s,None).effective()
            requested={**s.effective(),"transport_retries":1,
                       "retrieval_version":"all" if g=="A" else "business-v2"}
            if actual!=requested:
                raise Stop("inconsistent_service_settings")
            spec["effective"][name+g]=actual
    if spec["model"]!=dict(provider="dashscope",
            endpoint="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            model="deepseek-v4-pro",temperature=0,enable_thinking=False,stream=False,
            redirects=False,proxy=False):
        raise Stop("invalid_endpoint")
    return spec,cats


def check_compatible(spec,pilot):
    for k in spec.keys()-{"stage","limits","order"}:
        if spec[k]!=pilot[k]:
            raise Stop("incompatible_pilot_"+k)


def pilot_ok(rows,usage):
    if len(rows)!=6 or usage["pending"] or {r["slot"] for r in rows}!={i+"/"+g for i in PILOT for g in "AEH"}:
        return False
    for r in rows:
        roles=[c["role"] for c in r["calls"]]
        if (not r["response"]["success"] or not r["chinese"] or
            any(c["status"]!="ok" or c["input"]<=0 or c["output"]<=0 for c in r["calls"])):
            return False
        if r["slot"].endswith("H"):
            if not {"planner","coder","validator"}<=set(roles) or not any(
                e.get("decision",{}).get("verdict")=="pass" for e in r["trace"]):
                return False
        elif roles!=["coder"]:
            return False
    return True


def checked_rows(wallet):
    rows=[r["result"] for r in wallet.rows if r["kind"]=="result"]
    if len({r["slot"] for r in rows})!=len(rows):
        raise Stop("duplicate_slot")
    return rows


def check_pilot(folder,spec):
    pilot=json.loads((folder/"run.json").read_bytes())
    check_compatible(spec,pilot)
    if pilot["stage"]!="pilot" or pilot["limits"]!=caps("pilot"):
        raise Stop("pilot_mismatch")
    wallet=Wallet(folder,pilot,True,readonly=True)
    if wallet.rows[-1]["kind"]!="complete" or not pilot_ok(checked_rows(wallet),wallet.usage()):
        raise Stop("pilot_not_ready")


def snapshot(folder,wallet,spec):
    rows=checked_rows(wallet)
    done={r["slot"] for r in rows}
    pending=[s for s in spec["order"] if s not in done]
    exceeded=[r["slot"] for r in rows if r["exit"]=="input_or_output_tier"]
    summary=dict(above_input_tier=exceeded,mode=spec["mode"],stage=spec["stage"],version=wallet.signature,
        denominator=len(spec["order"]),finished=len(rows),remaining=pending,
        usage=wallet.usage(),pilot_valid=pilot_ok(rows,wallet.usage()) if spec["stage"]=="pilot" else None,
        stop=[e for e in wallet.rows if e["kind"]=="stop"],
        paid_dispatches=0 if spec["mode"]=="dry" else wallet.usage()["calls"])
    for name,data in [("raw.jsonl",b"".join(canonical(x)+b"\n" for x in rows)),
                      ("receipt.json",canonical(summary))]:
        p=folder/name
        tmp=p.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(p)
    return summary


def process(folder,spec,cats,session,resume=False):
    import httpx
    if spec["mode"]=="dry" and not isinstance(session._transport,httpx.MockTransport):
        raise Stop("mock_required")
    if spec["mode"]=="live" and not getattr(session,"p21_authorized",False):
        raise Stop("unapproved_session")
    wallet=Wallet(folder,spec,resume)
    done={r["slot"] for r in checked_rows(wallet)}
    if not done.issubset(spec["order"]):
        raise Stop("order_drift")
    stage=spec["stage"]
    # A crashed request can have consumed its budget. Do not silently send it twice.
    interrupted={e["slot"] for e in wallet.rows if e["kind"]=="begin"}-done
    for q,arm in schedule(stage):
        slot=q["id"]+"/"+arm
        if slot in done:
            continue
        name=q["id"].split("-")[0]
        transport=Adapter(session,wallet,slot)
        runner=PairedService(cats[name],config(name,arm),transport)
        if (spec["effective"][name+arm]!=runner.effective() or spec["model"]!=model_spec()
                or transport.target!=TARGET or caps(stage)!=spec["limits"] or
                cats[name].permissions!=spec["databases"][name]["permissions"]):
            raise Stop("preflight_drift")
        started=time.perf_counter()
        if slot in interrupted:
            result=dict(success=False,exit_reason="interrupted",trace=[])
            transport.calls=[e for e in wallet.rows if e["kind"]=="attempt" and e["slot"]==slot]
        else:
            try:
                wallet.remaining()
            except Stop as exc:
                wallet.append("stop",slot=slot,reason=str(exc))
                break
            wallet.append("begin",slot=slot)
            result=runner(q["question"])
        response=public_response(result,slot).model_dump()
        attempts=[a for e in result["trace"] for a in e.get("candidates",[])]
        executed=[a["sql"] for a in attempts if a["success"]]
        stored=dict(slot=slot,version=wallet.signature,ms=round((time.perf_counter()-started)*1000,3)
            if slot not in interrupted else None,
            chinese=any("\u4e00"<=c<="\u9fff" for c in q["question"]),
            mode=spec["mode"],calls=transport.calls,trace=result["trace"],
            raw_sql=[c.get("content") for c in transport.calls if c["role"]=="coder"],
            first_sql=executed[0] if executed else None,last_sql=executed[-1] if executed else None,
            final_sql=response["sql"],response=response,exit=result["exit_reason"])
        wallet.append("result",result=stored)
        if transport.failure or result["exit_reason"] in ("model_error","retrieval_error","deadline"):
            wallet.append("stop",slot=slot,reason=transport.failure or result["exit_reason"])
            break
    if len(checked_rows(wallet))==len(spec["order"]):
        wallet.append("complete")
    return snapshot(folder,wallet,spec)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("pilot","full"))
    p.add_argument("--live",action="store_true")
    p.add_argument("--approval")
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    mode="live" if args.live else "dry"
    root=BASE/mode
    print("Stage",args.stage,mode,model_spec(),caps(args.stage),flush=True)
    if args.live and not args.approval:
        raise Stop("new_approval_required")
    with exclusive(root):
        folder=root/args.stage
        if not args.resume and (folder/"run.json").exists():
            raise Stop("already_started")
        folder.mkdir(exist_ok=True)
        spec,cats=prepare(args.stage,mode)
        if args.stage=="full":
            check_pilot(root/"pilot",spec)
        context=live_session(args.stage,args.approval) if args.live else mock_session()
        with context as client:
            try:
                receipt=process(folder,spec,cats,client,args.resume)
            except KeyboardInterrupt:
                snapshot(folder,Wallet(folder,spec,True,readonly=True),spec)
                raise Stop("operator_interrupt") from None
        print(json.dumps(receipt,ensure_ascii=False))
        if receipt["remaining"] or receipt["pilot_valid"] is False:
            raise Stop("batch_incomplete_or_failed")


if __name__=="__main__":
    try:
        main()
    except Stop as exc:
        raise SystemExit(str(exc)) from None
