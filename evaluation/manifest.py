"""Hash the current checkout and evaluation outputs. Does not read .env."""
from importlib.metadata import version
import json
import platform
import sqlite3
from evaluation.common import OUT, ROOT, save, cases, DB_HASH
from evaluation.stage_model import digest, DIGESTS

PROJECT = ROOT.parent


def main():
    cases()
    files = []
    for part in ("backend", "tests", "evaluation"):
        files.extend((PROJECT / part).rglob("*.py"))
    for folder, glob in [("evaluation/baseline", "*.txt"), ("evaluation/data", "*.json*"),
                         ("evaluation/data", "*.sql"), ("frontend/src", "*.jsx")]:
        files.extend((PROJECT / folder).glob(glob))
    files.extend(PROJECT / fname for fname in ["requirements.txt", "requirements-local.txt", "config.py",
                                               "frontend/package-lock.json", "frontend/package.json"])
    pins = ["langchain-core", "langchain-openai", "openai", "pydantic", "tenacity", "sqlglot", "uvicorn",
            "fastapi", "onnxruntime", "tokenizers", "numpy", "httpx", "pytest", "rank-bm25", "python-dotenv"]
    base = PROJECT / "AskData-项目深度学习课程" / "AskData-main"
    before = {}
    if (base / "backend").is_dir():
        before = {p.relative_to(base).as_posix(): digest(p) for p in (base / "backend").rglob("*.py")}
    reports = {p.name: digest(p) for p in sorted(OUT.iterdir())
               if p.is_file() and p.name != "manifest.json" and p.suffix in {".json", ".jsonl", ".csv"}}
    for stem in ("generation_test", "agent_test"):
        for suffix, tag in [("", "gemma3:1b"), ("_llama3", "llama3:8b")]:
            report = json.loads((OUT / (stem + suffix + ".json")).read_text(encoding="utf8"))
            if report["model"] != DIGESTS[tag]:
                raise ValueError("Unexpected model revision")
    save("manifest.json", dict(
        scope="Post-run hashes. Source includes later reporting, documentation and CLI changes.",
        git=None, original_backend_sha256=before, database_sha256=DB_HASH,
        python=platform.python_version(), sqlite=sqlite3.sqlite_version,
        packages={name: version(name) for name in pins},
        ollama_model_sha256=DIGESTS,
        source_sha256={p.relative_to(PROJECT).as_posix(): digest(p) for p in sorted(files)},
        results_sha256=reports))
    print("hashed", len(files), "sources and", len(reports), "artifacts")


if __name__ == "__main__":
    main()

