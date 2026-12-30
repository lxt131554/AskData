"""Offline Chinook falsification tests. Never import this module into inference.

Run after phase2.score. Only trusted fixture SQL can write to a temporary
SQLite copy. All gold and candidate queries go through execute_sql.
"""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest.mock import patch

from backend.sql import sql_executor
from evaluation.audit_matches import CHANGES, EXTRA
from evaluation.common import DB_HASH, ROOT, cases, matches
from evaluation.data.build import DB, require
from evaluation.data.counterexamples import mutate


# Synthetic variants shared by all matched cases and groups, including
# development cases. They are diagnostics, never new labelled questions.
SALES = (
    """UPDATE InvoiceLine SET Quantity = 2 + InvoiceLineId % 5
       WHERE InvoiceLineId % 7 = 0 OR InvoiceId IN (2,177)""",
    """UPDATE InvoiceLine SET UnitPrice = CASE WHEN InvoiceId=2 THEN 0.59 ELSE 0.79 END
       WHERE InvoiceLineId % 11 = 0 OR InvoiceId=2""",
    """UPDATE Invoice SET Total = (SELECT ROUND(SUM(l.UnitPrice * l.Quantity),2)
       FROM InvoiceLine l WHERE l.InvoiceId = Invoice.InvoiceId)""",
    """UPDATE Invoice SET BillingCountry='Canada', BillingState='ON',
       BillingCity='Toronto', BillingAddress=NULL, BillingPostalCode=NULL
       WHERE InvoiceId % 13=0 AND BillingCountry <> 'Canada'""",
    "UPDATE Invoice SET InvoiceDate='2023-06-30 23:59:59' WHERE InvoiceId=177",
    "UPDATE Invoice SET InvoiceDate='2024-12-31 12:00:00' WHERE InvoiceId=311",
    "UPDATE Invoice SET InvoiceDate='2022-12-31 12:00:00' WHERE InvoiceId=144",
    "UPDATE Invoice SET InvoiceDate='2020-12-30 22:15:00' WHERE InvoiceId=2",
    "UPDATE Invoice SET InvoiceDate='2026-01-03 08:07:00' WHERE InvoiceId=3",
)

CATALOG = (
    """INSERT INTO Employee(EmployeeId,LastName,FirstName,HireDate)
       VALUES (9901,'Baker','Ken','2005-01-04'), (9902,'Adams','Alice','2005-05-12')""",
    """INSERT INTO Customer(CustomerId,FirstName,LastName,Country,Phone,Email)
       VALUES (9901,'Sally','Yu','Germany','555-9001','sally@example.invalid'),
              (9902,'Andrew','Li','Germany',NULL,'andrew@example.invalid'),
              (9903,'Ruby','Li','Brazil','555-9003','ruby@example.invalid')""",
    "INSERT INTO Genre VALUES (9901,'A/B')",
    "INSERT INTO Artist VALUES (9901,'The Stage'), (9902,'Theory'), (9903,'the Archive')",
    """INSERT INTO Album VALUES (9901,'ZZZ Live',1), (9902,'A Concert',22),
       (9903,'AAA Studio',90), (9904,'Best of Stage',9901)""",
    """INSERT INTO Track(TrackId,Name,AlbumId,MediaTypeId,GenreId,Composer,Milliseconds,Bytes,UnitPrice)
       VALUES (9901,'Echo',9901,2,25,NULL,860125,900000,1.00),
              (9902,'Echo',9901,1,25,'Anne',860125,1000000,0.89),
              (9903,'Echo',9902,2,25,'Mike',600000,1200000,0.89),
              (9904,'Echo',9903,1,1,NULL,300000,2000000,0.99),
              (9905,'Echo',9903,2,2,'Amy',300001,2000001,0.99),
              (9906,'Echo',9903,1,2,'Amy',300002,2000002,0.99),
              (9907,'Echo',9903,1,2,'Amy',300003,2000003,0.99),
              (9908,'Echo',9903,1,2,'Amy',300004,2000004,0.99)""",
    "INSERT INTO Playlist VALUES (9901,'Movies'), (9902,'Quiet')",
    """INSERT INTO PlaylistTrack VALUES (5,9901),(11,9901),(11,9902),(17,9905),
       (17,9906),(17,9907),(12,9904),(16,9901)""",
)

TARGETS = [
    *(("legacy_" + uid, uid, (sql,)) for uid, (_, sql) in CHANGES.items()),
    *(("extra_" + uid, uid, (sql,) if sql else ()) for uid, _, sql in EXTRA),
    *(("mutate_" + uid, uid, ()) for uid in ("T028", "T030", "T038")),
]
VARIANTS = [("sales", None, SALES), ("catalog", None, CATALOG), *TARGETS]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _ReverseScan:
    """Set a connection-local flag before execute_sql installs its authorizer."""
    def __getattr__(self, name):
        return getattr(sqlite3, name)

    @staticmethod
    def connect(*args, **kwargs):
        db = sqlite3.connect(*args, **kwargs)
        try:
            db.execute("PRAGMA reverse_unordered_selects=ON")
            require(db.execute("PRAGMA reverse_unordered_selects").fetchone() == (1,),
                    "SQLite reverse_unordered_selects unavailable")
            return db
        except BaseException:
            db.close()
            raise


def make_copy(source, path, uid, statements):
    with closing(sqlite3.connect(path)) as conn:
        source.backup(conn)
        conn.execute("PRAGMA foreign_keys=ON")
        with conn:
            if statements:
                for statement in statements:
                    require(conn.execute(statement).rowcount > 0, (uid, "empty change"))
            else:
                mutate(conn, uid)
        require(conn.total_changes and not conn.execute("PRAGMA foreign_key_check").fetchall(),
                (uid, "invalid fixture"))
        require(not conn.execute("""SELECT 1 FROM Invoice i WHERE i.Total IS NOT (
                SELECT ROUND(SUM(l.Quantity * l.UnitPrice),2) FROM InvoiceLine l
                WHERE i.InvoiceId=l.InvoiceId) LIMIT 1""").fetchone(), (uid, "invoice total"))
        return conn.total_changes


def check_variant(rows, data, variant, path, modified=0):
    references = {}
    for row in rows:
        uid = row["id"]
        case = data[uid]
        if uid not in references:
            gold = sql_executor.execute_sql(case["sql"], path)
            require(gold["success"] and not gold["truncated"], (uid, variant, "reference"))
            if variant == "reverse":
                require(matches(case, gold), (uid, "unstable reference ordering"))
            references[uid] = gold
        gold = references[uid]
        result = sql_executor.execute_sql(row["sql"], path)
        complete = result["success"] and not result["truncated"]
        same = matches({**case, "expected": gold["rows"]}, result) if complete else None
        row["checks"].append(dict(
            variant=variant, modified=modified, expected=gold["rows"],
            reference_changed=not matches(case, gold), actual=result["rows"],
            error=result["error_code"], truncated=result["truncated"], matched=same,
        ))


def classify(row):
    checks = row["checks"]
    row["failed"] = [c["variant"] for c in checks if c["matched"] is False]
    row["incomplete"] = [c["variant"] for c in checks if c["matched"] is None]
    if not row["final"]:
        return "not_matched"
    if row["failed"]:
        return "disproved"
    if not checks or row["incomplete"]:
        return "untested"
    return "survived"


def audit(run, scores):
    require(run["split"] in ("dev", "test"), "invalid split")
    data = {c["id"]: c for c in cases(run["split"])}
    require(set(run["ids"]) <= data.keys(), "unknown ID")
    require(len(set(run["ids"])) == len(run["ids"]), "repeated ID")
    require(len(set(run["groups"])) == len(run["groups"]), "repeated group")
    require(digest(DB) == DB_HASH, "unexpected database")
    rows = []
    seen = set()
    for record in scores:
        uid, group = record["id"], record["group"]
        require(uid in run["ids"] and group in set(run["groups"]), (uid, group, "outside run"))
        require((uid, group) not in seen, (uid, group, "duplicate score"))
        seen.add((uid, group))
        require(type(record["final"]) is bool, (uid, group, "invalid final"))
        row = dict(id=uid, group=group, final=record["final"], checks=[])
        if row["final"]:
            row["sql"] = record["sql"]
            require(matches(data[uid], sql_executor.execute_sql(row["sql"], DB)),
                    (uid, group, "cannot replay original match"))
        rows.append(row)
    accepted = [row for row in rows if row["final"]]
    # Single-process audit only. The module-local adapter leaves sqlite3.connect
    # in every other module unchanged and keeps the production SQL guard intact.
    ordered = [row for row in accepted if data[row["id"]]["ordered"]]
    with patch.object(sql_executor, "sqlite3", _ReverseScan()):
        check_variant(ordered, data, "reverse", DB)
    tmp = ROOT.parent / ".runtime"
    tmp.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as source:
        source.execute("PRAGMA query_only=ON")
        with TemporaryDirectory(dir=tmp, prefix="semantic-") as work:
            for name, uid, statements in VARIANTS:
                relevant = [row for row in accepted if uid is None or uid == row["id"]]
                if relevant:
                    path = Path(work) / (name + ".db")
                    modified = make_copy(source, path, uid, statements)
                    check_variant(relevant, data, name, path, modified)
    require(digest(DB) == DB_HASH, "database changed")
    for row in rows:
        row["status"] = classify(row)
    return rows


def render(run, rows, score_hash):
    lines = [
        "# 反例复核",
        "",
        f"模型 {run['provider']} / {run['model']}，数据分组 {run['split']}。"
        f"已评分 {len(rows)} / {len(run['groups']) * len(run['ids'])} 条。"
        "只复核原库匹配的最终回答，未运行题不计分。",
        "",
        "|组|已评分/计划|原库匹配|反例证伪|全部适用检查未检出|未测完|有限反例通过率|参考口径上界|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in run["groups"]:
        counts = Counter(r["status"] for r in rows if r["group"] == group)
        total = sum(counts.values())
        matched = total - counts["not_matched"]
        failed, survived, skipped = (counts[k] for k in ("disproved", "survived", "untested"))
        passed = f"{survived/total:.2%}" if total else "—"
        upper = f"{(matched-failed)/total:.2%}" if total else "—"
        lines.append(f"|{group}|{total}/{len(run['ids'])}|{matched}|{failed}|{survived}|"
                     f"{skipped}|{passed}|{upper}|")
    lines += [
        "",
        "有限反例通过率以所有已评分题为分母，分子要求原库匹配且每项适用检查都完成并一致。"
        "参考口径上界还计入未测完且尚无反例的题，假设参考 SQL 和比较规则成立。"
        "同题多个反例只扣一次。查询出错或截断单列为未完成检查。"
        "若同时有明确失配则优先归为证伪。原库未匹配包含拒答和失败。",
        "",
        "**独立语义正确率仍未知。** 未发现差异只能说明通过了这里列出的有限检查。"
        "这些样例沿用参考 SQL，存在共同偏差，无法代替独立业务审核或跨库盲测。",
        "",
        "## 检查方法",
        "",
        "- 所有原库匹配题均在两份独立合成变体上执行。sales 改动购买数量、成交价、"
        "账单地址与日期边界并重算发票总额。catalog 增加重名、空值、时长并列、"
        "同一专辑多条 Opera 曲目等情形。两份都从未改动的 Chinook 副本出发。",
        "- 有序题另在原库只读连接开启 reverse_unordered_selects，先确认参考顺序稳定。"
        "此设置不能保证每种查询计划都反转。",
        "- 另有 11 个按题适用的历史变体。legacy 与 extra 来自 evaluation/audit_matches.py，"
        "mutate 来自 evaluation/data/counterexamples.py。这些诊断含历史事后选例。",
        "- 变体逐份校验外键及发票总额。预测与参考均走项目只读执行器，"
        "用 evaluation/common.py 的 matches 比较，沿用有序、多重集和浮点六位规则。",
        "",
        "## 需复查的匹配题",
        "",
    ]
    flagged = [r for r in rows if r["failed"] or r["incomplete"]]
    for row in flagged:
        lines.append(f"- {row['group']} / {row['id']} 失配 {', '.join(row['failed']) or '无'}，"
                     f"未完成 {', '.join(row['incomplete']) or '无'}")
    if not flagged:
        lines.append("当前没有发现明确失配或执行不完整的检查。")
    lines += [
        "",
        "逐题 SQL、参考值和实际值见 [semantic.jsonl](semantic.jsonl)。"
        "reference_changed 标记该变体是否改变了参考结果。"
        "参考值未变时也可能发现差异。未执行原库匹配题以外的反例。",
        "",
        f"- SQLite {sqlite3.sqlite_version}",
        f"- 数据库 SHA-256 {DB_HASH}",
        f"- 评分输入 SHA-256 {score_hash}",
        f"- 复核脚本 SHA-256 {digest(Path(__file__))}",
        "",
    ]
    return "\n".join(lines)


def main(folder):
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text(encoding="utf-8-sig"))
    content = (folder / "scores.jsonl").read_bytes()
    scores = [json.loads(line) for line in content.decode("utf-8-sig").splitlines()]
    rows = audit(run, scores)
    report = render(run, rows, hashlib.sha256(content).hexdigest())
    output = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    require(content == (folder / "scores.jsonl").read_bytes(), "scores changed during audit")
    (folder / "semantic.jsonl").write_bytes(output.encode("utf-8"))
    (folder / "semantic.md").write_bytes(report.encode("utf-8"))
    print(dict(Counter(r["status"] for r in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
