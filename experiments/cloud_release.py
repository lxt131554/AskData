"""Standard-library integrity check for the closed DashScope delivery. No model or network."""
import argparse
import difflib
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import zipfile

from experiments import release
from experiments.cloud_billing import audit

ROOT = release.ROOT
DIR = ROOT/"evidence/cloud_review"
MANIFEST = DIR/"release.json"
DIFF = DIR/"changes.diff"
ARCHIVE = DIR/"prior"
PILOT = release.LIST
P0 = release.BASE
NAME = "AskData-百炼五组与P1复核-20261222.zip"


def require(ok, error):
    if not ok:
        raise ValueError(error)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def tracked():
    files = set(release.members()) | {PILOT, ARCHIVE/".env.example"}
    files.discard(MANIFEST)
    return sorted(files)


def make():
    require(not MANIFEST.exists() and not DIFF.exists(),"Immutable release already exists")
    prior=read(PILOT)["files"]
    changes, diff = [], []
    for f in tracked():
        name = f.relative_to(ROOT).as_posix()
        if not (name==".env.example" or (f.suffix==".py" and name.startswith(
                ("backend/","phase2/","experiments/","tests/")))):
            continue
        if prior.get(name)==release.digest(f):
            continue
        old=ARCHIVE/name
        require(old.exists()==(name in prior), "missing predecessor "+name)
        changes.append(name)
        def lines(p):
            return p.read_text(encoding="utf8").splitlines(keepends=True)
        diff.extend(difflib.unified_diff(lines(old) if old.exists() else [],lines(f),
                    fromfile="a/"+name if old.exists() else "/dev/null",tofile="b/"+name))
    DIFF.write_bytes("".join(diff).encode())
    info=dict(scope="DashScope regression, offline evidence, P1 implementation and pilot predecessor",
        git=None, excluded=["weights","environments","secrets","learning material","manifest itself"],
        predecessor=release.digest(PILOT),p0=release.PREVIOUS,
        inference=read(ROOT/"evidence/dashscope/core_01/run.json")["version"],changes=changes,
        files={p.relative_to(ROOT).as_posix():release.digest(p) for p in tracked()})
    with MANIFEST.open("x",encoding="utf8",newline="\n") as out:
        json.dump(info,out,ensure_ascii=False,indent=2)
        out.write("\n")


def safe(name, data):
    if name.endswith(".zip"):
        with zipfile.ZipFile(BytesIO(data)) as z:
            for n in z.namelist():
                safe(n,z.read(n))
        return
    p=Path(name)
    require(not (p.name.startswith(".env") and p.name!=".env.example"),"environment file "+name)
    require(not re.search(rb"sk-[A-Za-z0-9_.-]{16,}",data),"credential pattern in "+name)


def check():
    release.check()
    m=read(MANIFEST)
    require(m["predecessor"]==release.digest(PILOT) and m["p0"]==release.PREVIOUS,"wrong predecessor")
    if P0.exists():
        require(release.digest(P0/"phase2/manifest.json")==m["p0"],"wrong P0 manifest")
    for n,h in m["files"].items():
        p=ROOT/n
        require(p.resolve().is_relative_to(ROOT) and not p.is_symlink() and release.digest(p)==h,"changed "+n)
        safe(n,p.read_bytes())
        if p.suffix==".json":read(p)
        if p.suffix==".jsonl":
            for line in p.read_text(encoding="utf8").splitlines():
                json.loads(line)
    report,questions,calls=audit()
    require(json.loads(json.dumps(report))==read(DIR/"billing/summary.json"),"billing report drift")
    require(len(questions)==305 and len(calls)==569 and m["inference"]==report["version"],"incomplete evidence")
    def records(name):
        return [json.loads(s) for s in (DIR/name).read_text(encoding="utf8").splitlines()]
    require(questions==records("billing/questions.jsonl") and calls==records("billing/calls.jsonl"),"billing rows drift")
    plan=read(DIR/"plan_check.json")
    require(len(plan["questions"])==60 and plan["new_calls"]==0,"offline plan check")
    matched = read(DIR/"counter/summary.json")["groups"]
    matrix=records("matrix.jsonl")
    diagnoses=records("diagnosis.jsonl")
    require(len(matrix)==60 and len(diagnoses)==300 and len(records("answers.jsonl"))==60,"missing reviews")
    lookup={(r["id"],r["group"]):r for r in diagnoses}
    require(len(lookup)==300,"duplicate diagnosis")
    for g in "ADEFH":
        require(sorted(r["id"] for r in matrix if r[g]["final"])==matched[g]["final"]["matched"],"match "+g)
        require(sorted(r["id"] for r in matrix if r[g]["kept"])==matched[g]["final"]["survived"],"checks "+g)
        for r in matrix:
            d=lookup[r["id"],g]
            require(r[g]["final"]==d["final"] and bool(d["issue"])!=r[g]["kept"],"reason "+g)
    trace=records("trace/questions.jsonl")
    require([n for row in trace for n in row["numbers"]]==[c["global_number"] for c in calls if not c["interrupted"]]
            and all(not r["differences"] for r in trace),"trace drift")
    links=0
    for f in [ROOT/"TASKS.md",ROOT/"本轮验收.md",ROOT/"evidence/dashscope/README.md",
              *(p for p in DIR.rglob("*.md") if ARCHIVE not in p.parents)]:
        body=re.sub(r'\x60{3}.*?\x60{3}',"",f.read_text(encoding="utf8"),flags=re.S)
        for path in re.findall(r'\]\(([^)\n]+)\)',body):
            if path.startswith('https://'):continue
            dest=(f.parent/path.split("#")[0]).resolve()
            require(dest.is_relative_to(ROOT) and dest.exists(),f"{f.name} -> {path}")
            links+=1
    print("Verified",len(m["files"]),"files,",links,"links,",len(m["changes"]),"changes,",
          len(calls),"dispatches,",len(diagnoses),"test outcomes. SHA256",release.digest(MANIFEST))


def package():
    path=ROOT.parent/NAME
    sources=[ROOT/n for n in read(MANIFEST)["files"]]+[MANIFEST]
    sources += [p for p in P0.rglob("*") if p.is_file() and
                p.name not in {".env"} and not set(p.parts)&{"__pycache__",".git",".runtime",".venv",".models","node_modules"}]
    sources += [ROOT/"docs/二次开发与消融实验.md",ROOT/"docs/简历与面试.md"]
    require(bool(P0.is_dir()) and not path.exists(),"missing P0 or existing package")
    for p in sources:
        require(p.resolve().is_relative_to(ROOT.parent) and not p.is_symlink(),"unexpected path")
        safe(p.name,p.read_bytes())
    with zipfile.ZipFile(path, "x",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sources:
            z.write(p,p.relative_to(ROOT.parent).as_posix())
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==len(sources),"package integrity")
        for p in sources:
            k=p.relative_to(ROOT.parent).as_posix()
            require(sha256(z.read(k)).hexdigest()==release.digest(p),"packaged file drift "+k)
    print(path, len(sources), "entries", path.stat().st_size, release.digest(path))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--create",action="store_true")
    parser.add_argument("--package",action="store_true")
    args=parser.parse_args()
    if args.create:make()
    check()
    if args.package:package()
