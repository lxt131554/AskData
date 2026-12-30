"""Replay the completed P0 H histories only. Run from P1 with python -B -m experiments.fixed."""
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from backend.sql.sql_executor import execute_sql
from backend.validation.constraints import check_result
from evaluation.common import cases, matches, DB_HASH
from evaluation.data.build import DB, require
from phase2 import probes, semantic
from phase2.prepare import ROOT, digest
from review_inputs.AskData_P0_replay import HASH, INDEX_DDL


LOG = ROOT / "phase2/runs/local8"
OUT = ROOT / "evidence/fixed"
LABELS = {
    "first": "① 首条 SQL",
    "execute": "② 仅执行报错重试",
    "rules": "③ 再加确定性检查",
    "judge": "④ 再沿用历史判定与回调",
    "p0": "H 原交付",
    "post": "H 原交付后再检查",
}


def replay(case, record, score):
    """Execute only historical successes. A prior rejection is never converted into a success."""
    uid = record["id"]
    attempts, calls = record["attempts"], record["calls"]
    require(len(attempts) == len(score["outcomes"]) > 0 and record["success"] == score["accepted"], uid)
    events = []
    for n, (a, old) in enumerate(zip(attempts, score["outcomes"]), 1):
        require(calls[a["call"] - 1]["role"] == "coder", (uid, n))
        match = False
        gate = None
        if a["executed"]:
            res = execute_sql(a["sql"], DB)
            require(res["success"] and res["truncated"] == a["truncated"] and
                    len(res["rows"]) == a["row_count"], (uid, n, "execution drift"))
            # No expected answers, case identifiers or archived scores reach the guard.
            gate = check_result(case["question"], a["sql"], res)
            match = matches(case, res)
            require(a["verdict"] in {"pass", "fail"} and calls[a["call"]]["role"] == "validator",
                    (uid, n, "missing historical verdict"))
        require(match == old["matched"], (uid, n, "score drift"))
        events.append(dict(n=n, call=a["call"], executed=a["executed"], error=a["error"],
                           sql=a["sql"], verdict=a.get("verdict"), truncated=a["truncated"],
                           gate=gate, match=match, failed=[]))
    require((record["success"] and events[-1]["match"]) == score["final"], uid)
    return events


def variants(items, gold):
    # One label per attempt ordinal permits a shared audit of all distinct (question, ordinal) pairs.
    selected = {}
    for item in items:
        for a in item["attempts"]:
            if a["match"]:
                selected[item["id"], str(a["n"])] = a
    rows = [dict(id=i, group=n, sql=a["sql"], final=True) for (i, n), a in selected.items()]
    spec = dict(ids=list(gold), split="test", groups=sorted({r["group"] for r in rows}))
    audited = semantic.audit(spec, rows)
    by_key = {(r["id"], r["group"]): r for r in audited}
    for case in probes.replay(audited):
        for r in case["details"]:
            by_key[r["id"], r["group"]]["checks"].extend(r["checks"])
    # Same index-only fixture as the external review, materialized for the protected executor.
    with TemporaryDirectory(dir=ROOT / ".runtime") as work:
        path = Path(work) / "index.db"
        with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as src, \
                closing(sqlite3.connect(path)) as dst:
            src.backup(dst)
            for sql in INDEX_DDL:
                dst.execute(sql)
            dst.commit()
        target = [r for r in audited if r["id"] == "T039"]
        semantic.check_variant(target, gold, "T039_index_only", path)
        for r in target:
            require(not r["checks"][-1]["reference_changed"], "index changed reference")
    for k, row in by_key.items():
        row["status"] = semantic.classify(row)
        require(not row["incomplete"] and row["checks"], (k, "missing counterexample comparison"))
        row["attempt"] = int(row.pop("group"))
        selected[k]["failed"] = row["failed"]
    return audited


def choose(arm, attempts, record):
    """Return stopping event, release, cause, retained call count. No synthetic repair."""
    if arm in {"p0", "post"}:
        a = attempts[-1]
        accepted = record["success"]
        blocked = arm == "post" and accepted and a["gate"]["action"] != "accept"
        return a, accepted and not blocked, "rule" if blocked else record["exit"], len(record["calls"])
    for a in attempts:
        if not a["executed"]:
            if arm != "first" and a["error"] == "sql_execution" and a is not attempts[-1]:
                continue
            return a, False, a["error"], a["call"]
        if arm in {"rules", "judge"} and a["gate"]["action"] != "accept":
            return a, False, "rule", a["call"]
        if arm != "judge":
            return a, True, "success", a["call"]
        if a["verdict"] == "pass":
            require(a is attempts[-1] and record["success"], "inconsistent historical pass")
            return a, True, "success", a["call"] + 1
        if a is attempts[-1]:
            return a, False, "validator", a["call"] + 1
    raise ValueError("No decision")


def project(arm, attempts, record):
    a, released, reason, stop = choose(arm, attempts, record)
    calls = record["calls"][:stop]
    require(len(calls) == stop, (record["id"], "bad cutoff"))
    passed = released and a["match"]
    summary_kept = arm in {"p0", "post"} and released and calls[-1]["role"] == "summarizer"
    return dict(attempt=a["n"], released=released, reason=reason,
                matched=passed, disproved=passed and bool(a["failed"]),
                survived=passed and not a["failed"], wrong=released and not passed,
                truncated=released and a["truncated"],
                blocked_matched=reason == "rule" and a["match"],
                blocked_survived=reason == "rule" and a["match"] and not a["failed"],
                calls=stop, roles=dict(Counter(c["role"] for c in calls)),
                input_tokens=sum(c["input_tokens"] for c in calls),
                output_tokens=sum(c["output_tokens"] for c in calls),
                retained_summary=summary_kept)


def aggregate(items, arm):
    totals = Counter()
    ids = {k: [] for k in ("released", "matched", "wrong", "disproved", "survived", "truncated",
                            "blocked_matched", "blocked_survived", "retained_summary", "unreleased",
                            "rule", "gained", "lost", "rewritten_wrong", "lost_to_no_answer",
                            "rejected_after_match", "corrected_after_checks", "lost_after_checks")}
    for item in items:
        uid, plans = item["id"], item["arms"]
        m, first = plans[arm], plans["first"]
        for k in ("calls", "input_tokens", "output_tokens"):
            totals[k] += m[k]
        totals["tokens"] += m["input_tokens"] + m["output_tokens"]
        totals["validator_calls"] += m["roles"].get("validator", 0)
        totals["summary_calls"] += m["roles"].get("summarizer", 0)
        flags = dict(m, unreleased=not m["released"], rule=m["reason"] == "rule",
                     gained=not first["matched"] and m["matched"],
                     lost=first["matched"] and not m["matched"],
                     rewritten_wrong=first["matched"] and m["wrong"],
                     lost_to_no_answer=first["matched"] and not m["released"],
                     rejected_after_match=not m["released"] and any(
                         a["match"] for a in item["attempts"][:m["attempt"]]),
                     corrected_after_checks=not first["survived"] and m["survived"],
                     lost_after_checks=first["survived"] and not m["survived"])
        for k in ids:
            if flags[k]:
                ids[k].append(uid)
    return dict(ids=ids, **totals, **{k: len(v) for k, v in ids.items()})


def show(ids):
    return "、".join(ids) or "无"


def check_summary(raw):
    # A single reviewed answer with explicit "track ID <integer>" mentions.
    # This extractor is not a general-purpose evaluation of free-text summaries.
    r = next(x for x in raw if x["id"] == "T006" and x["group"] == "H")
    require(r["calls"][-1]["role"] == "summarizer", "summary missing")
    result = execute_sql(r["attempts"][-1]["sql"], DB)
    require(result["success"] and result["truncated"], "unexpected T006")
    ids = [row[0] for row in result["rows"][:5]]
    text = r["calls"][-1]["content"]
    mentions = list(map(int, re.findall(r"\btrack ID (\d+)\b", text, re.IGNORECASE)))
    require(len(mentions) == 5, "inspect T006 wording")
    return dict(id=r["id"], summary=text, requested_first_five=ids,
                mentions=mentions, mismatched=mentions != ids)


def render(summary):
    s = summary["arms"]
    first, execute, rules, judge, base, post = s.values()
    blocked = post["ids"]["rule"]
    sample = summary["summary_spotcheck"]
    lines = [
        "# 固定候选回放 · 60 道 H 组已知回归题", "",
        f"基于同一批 Llama 3 8B 的历史首轮候选，SQLite {summary['sqlite']} 只读复放 "
        f"{summary['replayed']} 次成功执行。{summary['attempts'] - summary['replayed']} 次历史执行错误或被拦截的候选保留原状态。"
        "本轮新增模型调用和 Token 均为 0。没有运行新版规划和生成，无法估算其真实增益。", "",
        f"在 H 原交付上增加末端检查，额外拦下 {len(blocked)} 题（{show(blocked)}）。"
        f"放行后原库失配从 {base['wrong']}/{base['released']} 变为 {post['wrong']}/{post['released']}，"
        f"原库匹配 {base['matched']}/60 → {post['matched']}/60，有限反例后保留 {base['survived']}/60 → {post['survived']}/60。"
        "拦截减少错误交付，同时降低覆盖。", "",
        "|路径|放行/60|原库匹配/60|证伪/匹配|暂未证伪/60|放行失配/放行|未交付/60|规则拦截/60|放行截断/放行|原库增/退|摘要错误/核查|调用|Token|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for arm, m in s.items():
        summary_cell = f"{int(sample['mismatched'])}/1（T006）" if arm == "p0" else "未测"
        lines.append(f"|{LABELS[arm]}|{m['released']}/60|{m['matched']}/60|{m['disproved']}/{m['matched']}|"
                     f"{m['survived']}/60|{m['wrong']}/{m['released']}|{m['unreleased']}/60|{m['rule']}/60|"
                     f"{m['truncated']}/{m['released']}|{m['gained']}/{m['lost']}|{summary_cell}|"
                     f"{m['calls']}|{m['tokens']:,}|")
    lines += [
        "", "① 到 ④ 依次在同一次历史请求里截取可观察前缀，比较截至 SQL 或判定的状态，不含摘要。① 执行通过就交付，"
        "② 仅当原记录为 sql_execution 时沿用实际的下一条生成，首次执行成功即停。③ 在②上增加规则，"
        "④ 在每次执行成功后先检查规则，命中即停，未命中才采用原 Validator 判定与之后的真实回调。"
        "同一条调用轨迹不会因为截取而产生新 SQL。警告不影响放行，也未让模型重新审阅。", "",
        "H 原交付保留历史整条调用链，H 原交付后再检查仅在末端应用一次规则，两行都包含已实际发生的摘要调用。"
        "开销列为旧轨迹累计调用及输入加输出 Token，未纳入未完成的五笔派发。"
        "不同路径复用同一段历史，不可相加，不表示对线上节省的实测。"
        "未交付含执行失败、策略或重复拦截、规则拒绝等。截断即使返回也计失配。", "",
        "原库增/退相对①计算，以原库匹配状态为准。增加只来自历史上真实生成并执行的候选。"
        "退包括首条匹配后改为失配以及最终未交付。反例对每条原库匹配候选重放首批变体、追加边界和适用的 T039 仅索引变体。"
        "按题去重，未证伪不代表独立语义正确。", "",
        "## 按题核对收益与代价", "",
        "|路径|首错后匹配|首匹配后错放|首匹配后未交付|规则拒绝原库匹配候选|其中未被反例证伪|证伪的放行题|",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, m in s.items():
        values = [show(m["ids"][k]) for k in ("gained", "rewritten_wrong", "lost_to_no_answer",
                                               "blocked_matched", "blocked_survived", "disproved")]
        lines.append(f"|{LABELS[arm]}|" + "|".join(values) + "|")
    lines += ["", "### 全部未交付题号", ""]
    lines += [f"- {LABELS[k]}（{m['unreleased']}/60） {show(m['ids']['unreleased'])}" for k, m in s.items()]
    lines += [
        "", "### 关键差异", "",
        f"- ② 相对①多用 {execute['calls'] - first['calls']} 次已记录调用和 "
        f"{execute['tokens'] - first['tokens']:,} Token。新增匹配 {show(execute['ids']['gained'])}。"
        "日期反例推翻 T032，仅改变访问路径的索引反例推翻 T039。"
        "两例均无法证明语义修复成功。",
        f"- ④ 相对③多用 {judge['calls'] - rules['calls']} 次已记录调用和 "
        f"{judge['tokens'] - rules['tokens']:,} Token，原库匹配 {rules['matched']} → {judge['matched']}，"
        f"未交付 {rules['unreleased']} → {judge['unreleased']}。T041 首答原库匹配，被历史判定退回后未交付，"
        "其首答已被反例证伪，无法确认为语义误拒。",
        "- T039 被规则拒绝时原库结果完整且匹配，增加索引后顺序反转。请同时查看两项指标。"
        "T007 的集合操作、T030 的连接键存在疑点，历史流程仍会放行，需继续核对业务语义。",
        "- ④ 在历史 Validator 之前检查，T045 的首次截断直接触发拒绝。H 原交付中该题已因后续 SQL 策略失败，"
        "所以④的规则拒绝比末端检查多一题。两者未交付总数相同。",
        f"- 原 H 有 {base['summary_calls']} 次模型摘要。此处只核对了 T006，"
        f"前五行 ID 为 {show(map(str, sample['requested_first_five']))}，摘要给出 {show(map(str, sample['mentions']))}。"
        "末端检查阻止该摘要交付，不计为摘要修对。未做整批摘要忠实度判分。",
        "", "## 复现", "",
        "在 P1 目录使用原引擎执行 `python -B -m experiments.fixed`，只写本目录和临时数据库副本。"
        "执行成功但行数、截断或原始得分与归档不一致时终止。"
        "跨引擎问题见 [版本复查](../engine/README.md)。", "",
        "[逐题路径、调用截止点及告警](questions.jsonl) · [反例期望与实际结果](checks.jsonl) · "
        "[汇总与题号](summary.json) · [原始轨迹](../../phase2/runs/local8/raw.jsonl) · "
        "[复放脚本](../../experiments/fixed.py)", "",
    ]
    return "\n".join(lines)


def main():
    require(Path.cwd().resolve() == ROOT, "Run from P1")
    require(not any(k.startswith("ASKDATA_SQL_") for k in os.environ), "Use archived SQL settings")
    for path, sha in HASH.items():
        require(digest(ROOT / path) == sha, ("Changed P0 input", path))
    spec = json.loads((LOG / "run.json").read_text(encoding="utf8"))
    require(sqlite3.sqlite_version == spec["sqlite"], "Use the P0 SQLite runtime for this comparison")
    gold = {c["id"]: c for c in cases("test")}
    raw = probes.read(LOG / "raw.jsonl")
    scores = probes.read(LOG / "scores.jsonl")
    require(len(raw) == len(scores) == 540, "Incomplete P0")
    items = []
    for line, (r, s) in enumerate(zip(raw, scores), 1):
        if r["group"] != "H":
            continue
        require((r["id"], "H") == (s["id"], s["group"]), line)
        case = gold[r["id"]]
        items.append(dict(id=r["id"], line=line, question=case["question"],
                          attempts=replay(case, r, s)))
    require(len(items) == len(gold) == 60 and {r["id"] for r in items} == set(gold), "H incomplete")
    checked = variants(items, gold)
    for item in items:
        r = raw[item["line"] - 1]
        item["arms"] = {k: project(k, item["attempts"], r) for k in LABELS}
    stats = {arm: aggregate(items, arm) for arm in LABELS}
    summary = dict(inputs=HASH, sqlite=sqlite3.sqlite_version, model=spec["model"], new_calls=0, new_tokens=0,
                   summary_spotcheck=check_summary(raw),
                   constraints_sha256=digest(ROOT / "backend/validation/constraints.py"),
                   script_sha256=digest(Path(__file__)), index_ddl=INDEX_DDL,
                   attempts=sum(len(r["attempts"]) for r in items),
                   replayed=sum(a["executed"] for r in items for a in r["attempts"]), arms=stats)
    require(digest(DB) == DB_HASH, "Source changed")
    prefixes = json.loads((LOG / "comparison.json").read_text(encoding="utf8"))["groups"]["H"]["prefixes"]
    for k, ref in zip(("first", "execute", "p0"), ("first_sql", "first_executed", "delivered")):
        old = prefixes[ref]
        require(old["matched"] == stats[k]["ids"]["matched"] and old["calls"] == stats[k]["calls"]
                and old["tokens_known"] == stats[k]["tokens"], (k, "unexpected prefix drift"))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, values in (("questions", items), ("checks", checked)):
        (OUT / (name + ".jsonl")).write_bytes("".join(json.dumps(v, ensure_ascii=False, allow_nan=False)
                                                     + "\n" for v in values).encode())
    (OUT / "summary.json").write_bytes((json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode())
    (OUT / "README.md").write_bytes(render(summary).encode())
    print("H trajectories:", len(items), "model calls made by replay: 0")


if __name__ == "__main__":
    main()
