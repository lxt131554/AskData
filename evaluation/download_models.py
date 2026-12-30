"""Fetch fixed public ONNX weights. No questions or local data leave the machine."""
import hashlib
import shutil
import urllib.request
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / ".models"
MODELS = {
    "embed": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "rerank": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
}

SHA256 = {
    "embed": {"tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
              "model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"},
    "rerank": {"tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
               "model.onnx": "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a"},
}


def _fetch(url, tmp, expected):
    for attempt in range(4):
        if tmp.exists() and hashlib.sha256(tmp.read_bytes()).hexdigest() == expected:
            return
        offset = tmp.stat().st_size if tmp.exists() and attempt < 3 else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as res:
                if res.status == 206 and not res.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise OSError("Invalid partial transfer")
                with tmp.open("ab" if res.status == 206 and offset else "wb") as out:
                    shutil.copyfileobj(res, out)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Integrity check failed for {tmp.name}")


def download(kind):
    repo, rev = MODELS[kind]
    dest = ROOT / kind
    dest.mkdir(parents=True, exist_ok=True)
    for name in ["tokenizer.json", "onnx/model.onnx"]:
        path = dest / Path(name).name
        expected = SHA256[kind][path.name]
        if not path.exists():
            tmp = path.with_suffix(".part")
            _fetch(f"https://huggingface.co/{repo}/resolve/{rev}/{name}", tmp, expected)
            tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected contents of existing {path}. Move it aside before retrying.")
        print(kind, name, expected, flush=True)


if __name__ == "__main__":
    for model in MODELS:
        download(model)
