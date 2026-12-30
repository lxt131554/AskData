"""One-way projection. Never import the reference set into model prompts."""
import json
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "phase2"
SNAP = P / "snapshots/phase1.zip"
FROZEN = "02668a26931a51e8f6cd9b25047f2ac5d31d01c3993148e890367b5af943fe8d"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def verify(*, inputs_only=False):
    meta = json.loads(SNAP.with_suffix(".json").read_text(encoding="utf8"))
    if digest(SNAP) != FROZEN or meta["sha256"] != FROZEN:
        raise ValueError("Incorrect phase1 archive")
    with ZipFile(SNAP) as z:
        if set(z.namelist()) != set(meta["files"]):
            raise ValueError("Archive list changed")
        for name, expected in meta["files"].items():
            if sha256(z.read(name)).hexdigest() != expected:
                raise ValueError("Archive changed: " + name)
            if inputs_only and not name.startswith(("data/", "evaluation/")):
                continue
            if not name.startswith("upstream/") and digest(ROOT/name) != expected:
                raise ValueError("Phase 1 file changed: " + name)
    return meta


def project():
    verify()
    with ZipFile(SNAP) as z:
        data = z.read("evaluation/data/cases.jsonl").decode("utf8")
    for split, n in (("dev", 24), ("test", 60)):
        items = [{"id": c["id"], "question": c["question"]}
                 for c in map(json.loads, data.splitlines()) if c["split"] == split]
        assert len({r["id"] for r in items}) == len(items) == n
        output = P / (split + ".jsonl")
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items).encode()
        if output.exists() and output.read_bytes() != body:
            raise ValueError("Refuse replacing " + str(output))
        if not output.exists():
            output.write_bytes(body)
        print(split, n, digest(output))


if __name__ == "__main__":
    project()

