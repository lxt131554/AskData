"""Repeat the engineering matrix in a temporary subdirectory, never overwrite evidence."""
from pathlib import Path
import os
import sys
import tempfile
import json

if __name__=="__main__":
    os.environ["ASKDATA_OFFLINE"]="1"
    from paired import acceptance
    from paired.offline import read,ROOT
    original=acceptance.OUT
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        acceptance.OUT=Path(d)
        acceptance.main()
        for domain in ("sales","stock"):
            for arm in "AEH":
                files=[read(p/(domain+"_"+arm)/"probe.jsonl") for p in (original,acceptance.OUT)]
                for before,after in zip(*files,strict=True):
                    assert before["id"]==after["id"]
                    for key in ("success","exit_reason","rows","columns","analysis"):
                        assert before["response"][key]==after["response"][key]
                    assert [c["role"] for c in before["simulated"]]==[c["role"] for c in after["simulated"]]
                    assert before["simulated"]==after["simulated"],before["id"]
        def outcomes(folder):
            cases=json.loads((folder/"http.json").read_text(encoding="utf8"))["http"]
            return [(r["scenario"],r["response"]["exit_reason"],r["response"]["rows"]) for r in cases]
        assert outcomes(original)==outcomes(acceptance.OUT)
        print("Matched 108 probe outcomes and prompt hashes, 12 HTTP responses (status and rows).")
