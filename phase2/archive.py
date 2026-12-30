"""Check P0 artifacts on disk without remote calls. An existing manifest is immutable."""
import argparse
import json
from pathlib import Path
import re
from urllib.parse import unquote
from phase2.prepare import ROOT, P, FROZEN, digest, verify


MANIFEST = P/"manifest.json"
BATCHES = ("legacy1b","legacy8b","pilot8","local8")


def files():
    yield ROOT/"TASKS.md"
    yield from sorted((ROOT/"tests").glob("test_phase2*.py"))
    for path in sorted(P.iterdir()):
        if path.is_file() and path!=MANIFEST and path.suffix in (".py",".md",".json",".jsonl",".txt"):
            yield path
    for folder in (P/"snapshots",*(P/"runs"/b for b in BATCHES)):
        yield from sorted(path for path in folder.iterdir() if path.is_file())


def check_links(path):
    text=re.sub(r'^(\x60{3}|~{3}).*?^\1\s*$','',path.read_text(encoding="utf8"),flags=re.M|re.S)
    targets=re.findall(r'\]\(([^)\n]+)\)',text)
    for link in targets:
        if link.startswith(("https://","http://","#")):
            continue
        target=(path.parent/unquote(link.split("#")[0])).resolve()
        if not target.is_relative_to(ROOT) or not target.exists():
            raise ValueError(f"Broken link in {path.name} to {link}")
    return len(targets)


def manifest():
    verify()
    run=json.loads((P/"runs/local8/run.json").read_text(encoding="utf8"))
    info={}
    for f in files():
        if not f.resolve().is_relative_to(ROOT) or f.is_symlink():
            raise ValueError("Unexpected path")
        name=f.relative_to(ROOT).as_posix()
        if f.suffix==".json":
            json.loads(f.read_text(encoding="utf8"))
        if f.suffix==".jsonl":
            for line in f.read_text(encoding="utf8").splitlines():
                json.loads(line)
        info[name]=digest(f)
    return {"scope":"P0 as delivered, including the task ledger. Later edits require a distinct snapshot.",
            "git":None,"frozen":FROZEN,"inference":run["version"],"model_sha256":run["target"]["digest"],
            "files":info}


def main(create=False):
    snapshot=manifest()
    if create:
        with MANIFEST.open("x",encoding="utf8") as f:
            json.dump(snapshot,f,ensure_ascii=False,indent=2)
            f.write("\n")
    expected=json.loads(MANIFEST.read_text(encoding="utf8"))
    if expected!=snapshot:
        changed=sorted(k for k in expected["files"].keys()|snapshot["files"].keys()
                       if expected["files"].get(k)!=snapshot["files"].get(k))
        raise ValueError(f"Evidence changed: {changed}")
    links=sum(check_links(f) for f in files() if f.suffix==".md")
    print("Verified P0 files",len(snapshot["files"]),"links",links,"manifest SHA-256",digest(MANIFEST))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--create",action="store_true",help="Create a first manifest, refusing to overwrite it")
    main(p.parse_args().create)

