"""Offline integrity check for the first P1 delivery. Does not change P0 or overwrite a release."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"evidence"
LIST=OUT/"release.json"
DIFF=OUT/"changes.diff"
BASE=ROOT.parent/"frozen-P0/AskData-main"
PREVIOUS="cfa3676435bc620d5c48f342555011f7108651fc705edc4e931f848aa61dcecd"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def members():
    keep=["config.py","TASKS.md","README.md","requirements.txt","requirements-local.txt",
          ".env.example",".gitignore","本轮验收.md","data/chinook.db"]
    for name in keep:
        yield ROOT/name
    for section in ("backend","tests","experiments","review_inputs","evidence","evaluation","phase2","frontend"):
        for f in sorted((ROOT/section).rglob("*")):
            if (not f.is_file() or f==LIST or f.name.startswith(".env") or
                set(f.parts)&{"__pycache__","node_modules","dist",".runtime",".git"}):
                continue
            if f.suffix.lower() not in (".md",".py",".html",".js",".jsx",".css",".png",".svg",
                                        ".json",".jsonl",".csv",".txt",".diff",".sql",".zip") and f.name!=".gitignore":
                continue
            if f.is_symlink() or not f.resolve().is_relative_to(ROOT):
                raise ValueError("Unexpected link")
            yield f


def make():
    if LIST.exists() or DIFF.exists():
        raise FileExistsError("Keep the delivered version unchanged")
    if digest(BASE/"phase2/manifest.json")!=PREVIOUS:
        raise ValueError("Wrong P0")
    changes=[]
    diff=[]
    for f in members():
        n=f.relative_to(ROOT).as_posix()
        if not (n.startswith(("backend/","phase2/","tests/","experiments/")) and f.suffix==".py"
                or n in ("config.py",".env.example")):
            continue
        old=BASE/n
        if old.is_file() and digest(old)==digest(f):
            continue
        changes.append(n)
        def lines(p):
            return [s+"\n" for s in p.read_text(encoding="utf8").splitlines()]
        diff.extend(difflib.unified_diff(lines(old) if old.exists() else [],lines(f),
                    fromfile="a/"+n if old.exists() else "/dev/null",tofile="b/"+n))
    with DIFF.open("x",encoding="utf8",newline="\n") as f:
        f.writelines(diff)
    record=dict(p0_manifest=PREVIOUS,scope="P1 source, experiments, tests, UI, frozen inputs, evidence and task ledger",
                excluded=["learning materials","local environments","secrets","model binaries","self"],
                git=None,changes=changes,files={f.relative_to(ROOT).as_posix():digest(f) for f in members()})
    with LIST.open("x",encoding="utf8") as out:
        json.dump(record,out,ensure_ascii=False,indent=2)
        out.write("\n")


def check():
    if digest(LIST)!="d92457a8f2cb53e04c22c43bb976fa307844a1dcaaeb0bcb58c23599c65ec9e1":
        raise ValueError("Unexpected pilot manifest")
    archive=OUT/"cloud_review/prior"
    m=json.loads(LIST.read_text(encoding="utf8"))
    if m["p0_manifest"]!=PREVIOUS:
        raise ValueError("Wrong predecessor")
    for n,h in m["files"].items():
        f=ROOT/n
        if (archive/n).is_file():
            f=archive/n
            if n=="evidence/dashscope/ledger.jsonl" and not (ROOT/n).read_bytes().startswith(f.read_bytes()):
                raise ValueError("Original pilot entries changed")
        if not f.resolve().is_relative_to(ROOT) or digest(f)!=h:
            raise ValueError("Changed: "+n)
        if f.suffix in (".json",".jsonl"):
            body=f.read_text(encoding="utf8")
            for s in body.splitlines() if f.suffix==".jsonl" else [body]:
                json.loads(s)
    links=0
    for n in ("本轮验收.md","TASKS.md","evidence/dashscope/README.md","evidence/engine/README.md",
              "evidence/fixed/README.md"):
        p=ROOT/n
        source=archive/n if (archive/n).exists() else p
        body=re.sub(r'\x60{3}.*?\x60{3}',"",source.read_text(encoding="utf8"),flags=re.S)
        for path in re.findall(r'\]\(([^)\n]+)\)',body):
            if path.startswith("https://"):
                continue
            if not (p.parent/path).exists():
                raise ValueError(f"Broken relative link {n} -> {path}")
            links+=1
    print("Verified",len(m["files"]),"files and",links,"links.",len(m["changes"]),"code/config changes.",digest(LIST))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--create",action="store_true")
    if parser.parse_args().create:
        make()
    check()
