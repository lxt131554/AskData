"""Additional post-run falsification. Never change the recorded baseline."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
import argparse

from evaluation.common import cases, DB_HASH, matches
from evaluation.data.build import DB, require
from phase2.prepare import ROOT, digest
from phase2 import verify_basic, verify_multi
from phase2.semantic import make_copy, check_variant

# Per-question stress tests chosen after inspecting predictions, no gold data in inference.
SCENARIOS = {
    "T010": ("AZ 从 7 笔变为 10 笔，检查是否把美国州写成固定枚举。", (
        """UPDATE Invoice SET BillingState='AZ', BillingCity='Phoenix', BillingPostalCode=NULL,
           BillingAddress=NULL WHERE InvoiceId IN (5,14,16) AND BillingCountry='USA'""",)),
    "T016": ("两类曲目的平均时长四舍五入到毫秒后相同，精确均值顺序和名称顺序相反。", (
        "UPDATE Track SET Milliseconds=Milliseconds+3721042 WHERE TrackId=2819",)),
    "T019": ("只将巴西账单 177 移至 2023 年上半年最后一秒，保持商品数量和地区不变。", (
        "UPDATE Invoice SET InvoiceDate='2023-06-30 23:59:59' WHERE InvoiceId=177",)),
    "T025": ("让第 5、6 名时长并列，按曲目 ID 破同分。增加一个可选的降序索引。", (
        "UPDATE Track SET Milliseconds=325041 WHERE TrackId=22",
        "CREATE INDEX fixture_duration ON Track(AlbumId, Milliseconds DESC, TrackId DESC, Name)")),
    "T027": ("曲目 3 改用与曲目 2 相同的名称。歌单 1 已包含两首，仍只能输出一次。", (
        "UPDATE Track SET Name='Balls to the Wall' WHERE TrackId=3",)),
    "T028": ("合成大单让 Latin 和 Rock 同为 826.65，核对按美分舍入后的名称次序。", (
        "UPDATE InvoiceLine SET Quantity=450 WHERE InvoiceLineId=2239",
        """UPDATE Invoice SET Total=(SELECT ROUND(SUM(UnitPrice * Quantity),2) FROM InvoiceLine
           WHERE InvoiceId=411) WHERE InvoiceId=411""")),
    "T032": ("只将美国账单 311 移至 2024 年末，最大文件仍属于该年。", (
        "UPDATE Invoice SET InvoiceDate='2024-12-31 12:00:00' WHERE InvoiceId=311",)),
    "T033": ("未售曲目 391 的可空专辑外键置空，保留歌单关系，检查多余内连接。", (
        "UPDATE Track SET AlbumId=NULL WHERE TrackId=391",)),
}


def read(path):
    return list(map(json.loads, path.read_text(encoding="utf8").splitlines()))


def replay(rows):
    """Run the same perturbations on any labelled set of SQL predictions."""
    reference = {c['id']:c for c in cases("test")}
    require(digest(DB)==DB_HASH, "DB changed")
    output = []
    (ROOT/".runtime").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT/".runtime") as tmp:
        with closing(sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)) as source:
            for uid,(desc,statements) in SCENARIOS.items():
                path = Path(tmp)/(uid+".db")
                changes = [s for s in statements if not s.startswith("CREATE INDEX")]
                modified = make_copy(source,path,uid,changes)
                with closing(sqlite3.connect(path)) as conn:
                    for stmt in statements:
                        if stmt.startswith("CREATE INDEX"):
                            conn.execute(stmt)
                    conn.commit()
                with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as conn:
                    conn.row_factory=sqlite3.Row
                    solver = verify_basic if uid<"T025" else verify_multi
                    calculated = solver.solve(conn)[uid]
                subset = [dict(id=uid,group=r["group"],status=r['status'],sql=r["sql"], checks=[])
                          for r in rows if r["id"]==uid and r['final']]
                control = dict(id=uid,group="reference",sql=reference[uid]["sql"],checks=[])
                check_variant([control,*subset],reference,"post_"+uid,path,modified)
                require(matches({**reference[uid],"expected":calculated},
                                {"success":True,"rows":control["checks"][0]["expected"]}), uid)
                require(all(r["checks"][0]["matched"] is not None for r in subset),uid)
                output.append(dict(id=uid,fixture=list(statements),python=calculated,details=subset))
    require(digest(DB)==DB_HASH, "DB changed")
    return output


def main(folder):
    folder = Path(folder)
    spec = json.loads((folder/"run.json").read_text(encoding="utf8"))
    reference = {c['id']:c for c in cases("test")}
    require(spec["split"]=="test" and set(spec["ids"])==set(reference), "60 test cases only")
    require(digest(DB)==DB_HASH, "DB changed")
    rows = read(folder/"semantic.jsonl")
    scores = read(folder/"scores.jsonl")
    require(len(scores)==len(rows)==len(set(spec['groups']))*60, "incomplete")
    require(all((a["id"],a["group"],a["final"])==(s["id"],s["group"],s["final"])
            and (not s['final'] or s['sql']==a['sql']) for a,s in zip(rows,scores)), "stale input")
    output = replay(rows)
    lines = ["# 事后追加边界检查", "",
        "下列变体在看过输出后设计，仅用于证伪。原始回归匹配和[第一组有限反例](semantic.md)保持不变。"
        "每个变体均单独复制原库、核验外键与总额、用另一套 Python 基表算法复算该题。"
        "所有组的该题原库匹配 SQL 都要执行，包括已经被其他变体证伪的结果。", "",
        "|题号|独立变化|适用组|失配组|此前未暴露的组|", "|---|---|---|---|---|"]
    extra = Counter()
    def groups(rr):
        return "、".join(sorted(r["group"] for r in rr)) or "无"
    for result in output:
        uid, subset = result["id"], result["details"]
        desc = SCENARIOS[uid][0]
        failed = [r for r in subset if not r["checks"][0]["matched"]]
        added = [r for r in failed if r["status"]=="survived"]
        extra.update(r["group"] for r in added)
        lines.append(f"|{uid}|{desc}|{groups(subset)}|{groups(failed)}|{groups(added)}|")
    lines += ["","|组|原库匹配|通过第一组检查|追加证伪|两组检查均未检出 / 60|","|---|---:|---:|---:|---:|"]
    for g in sorted(spec['groups']):
        before=sum(r["status"]=="survived" and r["group"]==g for r in rows)
        hit=sum(r['final'] and r['group']==g for r in rows)
        lines.append(f"|{g}|{hit}|{before}|{extra[g]}|{before-extra[g]}/60|")
    lines += ["","同一组题只扣一次。条件均为合成，反例的发现概率取决于检查内容。未检出不能证明 SQL 等价，"
             "两组检查均未检出数不能作为全新盲测成绩或独立审核正确率。T025 的索引仅为一种可能的物理访问路径，"
             "特定版本的 SQLite 即使未严格指定次序也可能碰巧返回正确顺序。",
             "","[逐项输入与预期、实际结果](probes.json) · [可执行脚本](../../probes.py)",""]
    (folder/"probes.json").write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding="utf8")
    (folder/"probes.md").write_text("\n".join(lines),encoding="utf8")
    print("Additional disproved",dict(extra))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    main(parser.parse_args().folder)

