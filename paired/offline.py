"""Audit-only CLI. There is deliberately no cloud client or path selector."""
import argparse
import json
import os
import platform
import sqlite3
from importlib.metadata import version
from time import perf_counter
from langchain_core.messages import AIMessage

if os.getenv("ASKDATA_OFFLINE") != "1":
    raise RuntimeError("Set ASKDATA_OFFLINE=1 before loading any project modules")

from backend.paired import Catalog, Settings, ServiceRun, DBS, ROOT, DATA, canonical, digest
from backend.service import public_response
from backend.retrieval.local_index import MODEL_DIR
from paired.score import check_freeze, read


class Script:
    target = ("offline","script-v1")

    def __init__(self, replies=()):
        self.replies = iter(replies)
        self.calls = []

    def client(self, role, target, temp):
        if target != Script.target or temp != 0:
            raise ValueError("Transport drift")
        outer = self

        class Client:
            def invoke(self,prompt,config=None,**kwargs):
                text = prompt.to_string()
                record = dict(role=role,prompt_sha=digest(text.encode()),
                              bytes=len(text.encode()),limit=kwargs["max_tokens"])
                outer.calls.append(record)
                reply = next(outer.replies)
                if callable(reply):
                    reply = reply(role,text)
                record["content"] = reply
                return AIMessage(content=reply)
        return Client()


def probe(role,prompt):
    # Schema-only plumbing probe. The same non-answer SQL is used on every question.
    if role=="planner":
        db = prompt.split("Database: ",1)[1].splitlines()[0]
        table = prompt.split("Table: ",1)[1].splitlines()[0]
        column = prompt.split("  - ",1)[1].split()[0]
        return json.dumps(dict(database=db, objects=[table+"."+column],
                          instruction="service probe",output="ping"))
    if role=="coder":
        return "SELECT 1 AS ping"
    if role=="validator":
        return '{"verdict":"pass","reason":"synthetic probe"}'
    raise ValueError("Unexpected model role")


def projection(database,split):
    if split=="regression" and database=="chinook":
        return ROOT/"phase2/test.jsonl"
    if split=="dev-v1" and database in ("sales","stock"):
        return DATA/(database+".jsonl")
    raise ValueError("Dataset/database mismatch")


def metadata(catalog,settings,split,transport):
    check_freeze()
    catalog.verify()
    if catalog.name!=settings.database or type(transport) is not Script or transport.target!=("offline","script-v1"):
        raise ValueError("Configuration mismatch")
    path = projection(settings.database,split)
    if split=="regression" and digest(path.read_bytes())!="2575342df5f76e08c388bd7cec6a235537138422834563f3656f18aca25fcac1":
        raise ValueError("Changed regression inputs")
    questions = read(path)
    if not all(set(q)=={"id","question"} for q in questions):
        raise ValueError("Unexpected label in projection")
    sources = [ROOT/"config.py", *sorted((ROOT/"backend").rglob("*.py")),
               *sorted((ROOT/"paired").glob("*.py"))]
    files = {p.relative_to(ROOT).as_posix():digest(p.read_bytes()) for p in sources}
    weights = {p.relative_to(MODEL_DIR).as_posix():digest(p.read_bytes())
               for p in sorted(MODEL_DIR.glob("*/*")) if p.name in ("model.onnx","tokenizer.json")}
    if len(weights)!=4:
        raise ValueError("Missing weights")
    spec = dict(protocol="offline-probe-v1",split=split,requested=settings.effective(),
        effective=ServiceRun(catalog,settings,transport).effective(),source_sha=digest(canonical(files)),sources=files,
        db_sha=DBS[catalog.name],schema_sha=catalog.schema_sha,index_sha=catalog.index_sha,
        permissions=catalog.permissions,weights=weights,projection_sha=digest(path.read_bytes()),
        freeze_sha=digest((ROOT/"paired/freeze.json").read_bytes()),ids=[q["id"] for q in questions],
        python=platform.python_version(),sqlite=sqlite3.sqlite_version,
        packages={k:version(k) for k in ("numpy","tokenizers","onnxruntime","rank-bm25",
                  "sqlglot","langchain-core","pydantic","fastapi","tenacity")},
        transport=list(transport.target),paid_calls=0,paid_cny=0)
    return spec,questions


def validate(spec,runner):
    if (spec["requested"]!=spec["effective"] or spec["effective"]!=runner.effective()
        or type(runner.transport) is not Script or list(runner.transport.target)!=spec["transport"]
        or runner.catalog.name!=runner.settings.database or runner.catalog.index_sha!=spec["index_sha"]
        or runner.catalog.permissions!=spec["permissions"] or spec["paid_calls"]!=0):
        raise ValueError("Requested/effective configuration mismatch")


def run(folder,catalog,settings,split,resume=False):
    spec,questions = metadata(catalog,settings,split,Script())
    validate(spec,ServiceRun(catalog,settings,Script()))
    spec_bytes = canonical(spec)
    signature = digest(spec_bytes)
    path = folder/"run.json"
    raw = folder/"probe.jsonl"
    if resume:
        if path.read_bytes()!=spec_bytes:
            raise ValueError("Incompatible resume")
    else:
        folder.mkdir(parents=True,exist_ok=False)
        path.write_bytes(spec_bytes)
    previous = read(raw) if raw.exists() else []
    if len(previous)>len(questions):
        raise ValueError("Too many records")
    for record,q in zip(previous,questions):
        checksum = record.pop("sha")
        if (record["id"]!=q["id"] or record["version"]!=signature or digest(canonical(record))!=checksum):
            raise ValueError("Invalid checkpoint")
    for q in questions[len(previous):]:
        script = Script([probe]*settings.max_calls)
        runner = ServiceRun(catalog,settings,script)
        validate(spec,runner)
        start = perf_counter()
        outcome = runner(q["question"])
        response = public_response(outcome,q["id"]).model_dump()
        record = dict(id=q["id"],version=signature,trace=outcome["trace"],response=response,
                      simulated=script.calls,ms=round(1000*(perf_counter()-start),3),
                      real_model="untested",paid_calls=0)
        record["sha"] = digest(canonical(record))
        with raw.open("ab") as file:
            file.write(canonical(record)+b"\n")
    return len(questions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--database",choices=DBS,required=True)
    p.add_argument("--split",choices=["dev-v1","regression"],default="dev-v1")
    p.add_argument("--strategy",choices=["A","E","H"],required=True)
    for key in ("judge","evidence","widen"):
        p.add_argument("--"+key,action=argparse.BooleanOptionalAction,default=None)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--schema-bytes",type=int,default=8192)
    args = p.parse_args()
    if not args.name.isascii() or not args.name.replace("_","").isalnum():
        p.error("Unsafe run name")
    full = args.strategy=="H"
    judge = args.judge if args.judge is not None else full
    s = Settings(args.database,args.strategy,judge,
                 args.evidence if args.evidence is not None else judge,
                 args.widen if args.widen is not None else full,args.schema_bytes)
    print("offline probes",run(ROOT/"evidence/p2"/args.name,Catalog(args.database),s,
                              args.split,args.resume))


if __name__=="__main__":
    main()
