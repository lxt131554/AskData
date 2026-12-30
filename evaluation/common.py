"""Shared test split, reproducible local result comparison and artifacts."""
import hashlib
import json
import math
from pathlib import Path
from collections import Counter
from config import DB_PATH, DB_NAME

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DB_HASH = "7651ba378ac2fcd0dfc3c66fb101f7a7eed3ba39a612ec642b96e20702061f15"


def cases(split="test"):
    if DB_NAME != "chinook" or hashlib.sha256(Path(DB_PATH).read_bytes()).hexdigest() != DB_HASH:
        raise ValueError("Expected original data/chinook.db")
    data = (ROOT / "data/cases.jsonl").read_text(encoding="utf-8")
    return [r for r in map(json.loads, data.splitlines()) if r["split"] == split]


def save(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
                            + "\n", encoding="utf-8")


def matches(case, result):
    if not result.get("success") or result.get("truncated"):
        return False
    def rows(data):
        return [tuple(round(x, 6) if isinstance(x, float) else x for x in r) for r in data]
    expected, got = rows(case["expected"]), rows(result["rows"])
    return got == expected if case["ordered"] else Counter(got) == Counter(expected)


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1] if values else None
