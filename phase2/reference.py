"""Reconstruct test answers using Python on base tables, including drift fixtures."""
from contextlib import closing
import json
import sqlite3
from tempfile import TemporaryDirectory
from pathlib import Path

from backend.sql.sql_executor import execute_sql
from evaluation.common import cases, matches, DB_HASH
from evaluation.data.build import DB, require
from phase2 import verify_basic, verify_multi, verify_sales
from phase2.prepare import digest, P, ROOT
from phase2.semantic import VARIANTS, make_copy


def recompute(db):
    db.row_factory = sqlite3.Row
    try:
        parts = [m.solve(db) for m in (verify_basic, verify_multi, verify_sales)]
        merged = {k:v for part in parts for k,v in part.items()}
        require(sum(map(len,parts)) == len(merged) == 60, "ID mismatch")
        return merged
    finally:
        db.row_factory = None


def compare(path, variant, uid=None):
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as conn:
        conn.execute("PRAGMA query_only=ON")
        python = recompute(conn)
    out = []
    for c in cases("test"):
        if uid and c["id"] != uid:
            continue
        raw = execute_sql(c["sql"], path)
        require(raw["success"] and not raw["truncated"], (c["id"],variant))
        if variant=="original":
            require(matches(c,raw), (c["id"],"snapshot drift"))
        generated = python[c["id"]]
        ok = matches({**c,"expected":generated},raw)
        out.append(dict(id=c["id"],fixture=variant,match=ok,python=generated,reference=raw["rows"]))
    return out


def main():
    require(digest(DB)==DB_HASH,"DB mismatch")
    results = compare(DB,"original")
    (ROOT/".runtime").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT/".runtime") as temp:
        with closing(sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)) as source:
            for name, uid, edits in VARIANTS:
                path = Path(temp)/(name+".db")
                make_copy(source,path,uid,edits)
                results.extend(compare(path,name,uid))
    require(digest(DB)==DB_HASH,"DB changed")
    report = ["# 回归题参考答案的算法交叉核对","",
        "Python 仅加载公开 Chinook 基表，按题意在内存里做连接、分组、集合运算、日期比较和排名。"
        "三个实现分别见 [T001–024](verify_basic.py)、[T025–042](verify_multi.py)、[T043–060](verify_sales.py)。"
        "金额按十进制累计，比较沿用原有顺序和浮点规则。生成 Python 答案后才与逐题 SQL 结果对照。"
        "作者在早先的审计中接触过部分标签，属于 AI 辅助的不同算法验证，不构成盲审或人工背书。",
        "", "原库、销售扰动和目录扰动各覆盖同一批 60 题，历史定向反例只检查指定题。"
        "这些检查不会增加题库规模。变体只落到临时副本，原库 SHA-256 复核通过。",
        "", "| 数据 | 结果一致 | 差异 |", "|---|---:|---|"]
    for name in dict.fromkeys(r["fixture"] for r in results):
        subset = [r for r in results if r["fixture"]==name]
        diff = [r["id"] for r in subset if not r["match"]]
        report.append(f"| {name} | {len(subset)-len(diff)}/{len(subset)} | {', '.join(diff) or '无'} |")
    report += ["","[逐题 Python 与参考值](reference.jsonl) · [运行入口](reference.py) · [反例定义](semantic.py)",
               "", "未发现差异只能说明被检查的数据实例给出一致结果。语义歧义、并列顺序和未覆盖的边界仍需复核。",""]
    (P/"reference.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in results),encoding="utf8")
    (P/"参考复算.md").write_text("\n".join(report), encoding="utf8")
    print(len(results),[(r["id"],r["fixture"]) for r in results if not r["match"]])


if __name__ == "__main__":
    main()

