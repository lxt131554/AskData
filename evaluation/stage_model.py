"""Copy a known Ollama model from an existing local library into the project."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from evaluation.common import ROOT

DIGESTS = {
    "gemma3:1b": "8648f39daa8fbf5b18c7b4e6a8fb4990c692751d49917417b8842ca5758e7ffc",
    "llama3:8b": "365c0bd3c000a25d28ddbf732fe1c6add414de7275464c4e4d1c3b5fcb5d8ad1",
}


def digest(file):
    sha = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def stage(source, name):
    target = ROOT.parent / ".models" / "ollama"
    manifest = Path("manifests/registry.ollama.ai/library").joinpath(*name.split(":"))
    if digest(source / manifest) != DIGESTS[name]:
        raise ValueError("Unknown model revision")
    meta = json.loads((source / manifest).read_bytes())
    files = [(Path("blobs") / obj["digest"].replace(":", "-"), obj["digest"].split(":")[1])
             for obj in [meta["config"], *meta["layers"]]]
    for path, expected in [*files, (manifest, DIGESTS[name])]:
        out = target / path
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".partial")
            shutil.copyfile(source / path, tmp)
            if digest(tmp) != expected:
                raise ValueError(f"Integrity failure: {path}")
            tmp.rename(out)
        elif digest(out) != expected:
            raise ValueError(f"Unexpected existing file: {path}")
    print(name, target, "verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("library", type=Path)
    cli.add_argument("tag", choices=DIGESTS)
    args = cli.parse_args()
    stage(args.library, args.tag)

