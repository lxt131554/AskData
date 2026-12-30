"""Offline P1 checks on completed H trajectories. Run in P1 with python -B -m experiments.cloud_fixed."""
from collections import Counter
import json
import os
from pathlib import Path
import sqlite3

from backend.sql.sql_executor import execute_sql
from backend.summary.summarizer import table_answer
from backend.validation.constraints import check_result
from evaluation.common import DB_HASH, cases, matches
from evaluation.data.build import DB, require
from experiments import fixed
from phase2 import compare, probes
from phase2.bench import QUESTION_HASH
from phase2.prepare import ROOT, digest
from phase2.score import score_one

SOURCE = ROOT / "evidence/dashscope/core_01"
OUT = ROOT / "evidence/cloud_review/fixed"


def load_inputs(source):
    spec = compare.read(source / "run.json")
    require(spec["sqlite"] == sqlite3.sqlite_version, "Use the original SQLite runtime")
    require(spec["db"] == digest(DB) == DB_HASH, "Changed database")
    labels = "evaluation/data/cases.jsonl"
    require(digest(ROOT / labels) == fixed.HASH[labels], "Changed reference cases")
    gold = {c["id"]: c for c in cases("test")}
    require(spec["split"] == "test" and spec["ids"] == list(gold) and len(gold) == 60, "Expected test set")
    questions = ROOT / "phase2/test.jsonl"
    actual = digest(questions)
    require(actual == QUESTION_HASH["test"] and probes.read(questions) == [
        dict(id=i, question=c["question"]) for i, c in gold.items()], "Question projection changed")
    if spec["provider"] == "dashscope":
        require(spec["groups"] == "AEFH" and spec["model"] == "deepseek-v4-pro"
                and spec["temperature"] == 0 and spec["target"]["enable_thinking"] is False
                and spec["fallback"] is None and spec["switches"]["ASKDATA_RESULT_CHECKS"] == "0"
                and spec["switches"]["ASKDATA_TABLE_ANSWER"] == "0"
                and spec["switches"]["ASKDATA_QUESTION_PLAN"] == "0", "Unexpected cloud baseline")
        # In core_01 the loop variable 'path' in phase2.bench ends on bailian.py.
        require(spec["projection"] in (actual, spec["sources"]["phase2/bailian.py"]), "Unknown projection")
    else:
        require(source == fixed.LOG and spec["projection"] == actual, "Expected archived local8 rehearsal")
    raw = probes.read(source / "raw.jsonl")
    keys = {(uid, g) for uid in gold for g in spec["groups"]}
    require(len(raw) == len(keys) and {compare.key(r) for r in raw} == keys and "H" in spec["groups"],
            "Need the completed group matrix")
    aligned = compare.align(source, spec, raw)
    paths = ["run.json", "raw.jsonl", "dispatch.jsonl"]
    stored = {}
    if (source / "scores.jsonl").exists():
        paths.append("scores.jsonl")
        scores = probes.read(source / "scores.jsonl")
        stored = {compare.key(s): s for s in scores}
        require(len(scores) == len(keys) and set(stored) == keys, "Incomplete scores")
    hashes = {f: digest(source / f) for f in paths}
    inputs = dict(baseline=hashes, version=spec["version"], database=DB_HASH, labels=fixed.HASH[labels],
                  recorded_projection=spec["projection"], actual_projection=actual,
                  projection_metadata_matches=actual == spec["projection"], orphan_dispatches=aligned["orphan"])
    return spec, raw, gold, stored, inputs


def replay(case, row, archived=None):
    score = score_one(case, row)
    if archived is not None:
        require(all(archived[k] == score[k] for k in ("outcomes", "accepted", "first", "final", "sql")),
                (row["id"], "score drift"))
    calls = row["calls"]
    events = []
    prev = 0
    for n, (a, label) in enumerate(zip(row["attempts"], score["outcomes"]), 1):
        index = a["call"]
        require(prev < index <= len(calls) and calls[index - 1]["role"] == "coder", (row["id"], n))
        end = index
        while end < len(calls) and calls[end]["role"] == "validator":
            end += 1
        prev = end
        verdict = a.get("verdict")
        require(not verdict or (a["executed"] and end > index), (row["id"], n, "unsupported verdict"))
        gate = None
        if a["executed"]:
            result = execute_sql(a["sql"], DB)
            require(result["success"] and result["truncated"] == a["truncated"]
                    and len(result["rows"]) == a["row_count"]
                    and matches(case, result) == label["matched"]
                    and not label["replay_error"] and not label["truncation_changed"],
                    (row["id"], n, "execution drift"))
            # Neither expected rows nor labels nor case identifiers are arguments of the guard.
            gate = check_result(case["question"], a["sql"], result)
        events.append(dict(n=n, call=index, judge_end=end, executed=a["executed"], sql=a["sql"],
                           error=a["error"], truncated=a["truncated"], verdict=verdict,
                           callback=a.get("callback"), gate=gate, match=label["matched"], failed=[]))
    require(not row["success"] or (events and events[-1]["verdict"] == "pass"),
            (row["id"], "inconsistent delivery"))
    return events


def choose(arm, attempts, row):
    """Historical prefixes stop at observed events only. Keep the cost of exhausted calls."""
    total = len(row["calls"])
    if not attempts:
        return None, False, row["exit"], total
    last = attempts[-1]
    if arm in ("p0", "post"):
        blocked = arm == "post" and row["success"] and last["gate"]["action"] != "accept"
        return last, row["success"] and not blocked, "rule" if blocked else row["exit"], total
    for a in attempts:
        if not a["executed"]:
            if arm != "first" and a["error"] == "sql_execution":
                if a is not last:
                    continue
                return a, False, row["exit"], total
            return a, False, a["error"], a["call"]
        if arm in ("rules", "judge") and a["gate"]["action"] != "accept":
            return a, False, "rule", a["call"]
        if arm != "judge":
            return a, True, "success", a["call"]
        if a["verdict"] == "pass":
            return a, True, "success", a["judge_end"]
        if not a["verdict"]:
            return a, False, "missing_verdict", a["judge_end"]
        if a is last:
            return a, False, "validator", total
    raise ValueError("Missing stopping point")


def project(arm, attempts, row):
    a, released, reason, stop = choose(arm, attempts, row)
    calls = row["calls"][:stop]
    require(len(calls) == stop, "Invalid cutoff")
    matched = bool(a and a["match"])
    survived = matched and not a["failed"]
    unknown = sum(c.get("input_tokens") is None or c.get("output_tokens") is None for c in calls)
    return dict(attempt=a["n"] if a else 0, released=released, reason=reason,
                matched=released and matched, wrong=released and not matched,
                survived=released and survived, disproved=released and matched and not survived,
                truncated=released and a["truncated"], blocked_matched=reason == "rule" and matched,
                blocked_survived=reason == "rule" and survived, calls=stop,
                roles=dict(Counter(c["role"] for c in calls)), missing_usage_calls=unknown,
                input_tokens=sum(c.get("input_tokens") or 0 for c in calls),
                output_tokens=sum(c.get("output_tokens") or 0 for c in calls),
                retained_summary=arm in ("p0", "post") and released and calls[-1]["role"] == "summarizer")


def render_candidate(item, row):
    """Only H deliveries enter here. A blocked query gets no hypothetical answer."""
    last = item["attempts"][-1]
    result = execute_sql(last["sql"], DB)
    require(check_result(item["question"], last["sql"], result) == last["gate"], item["id"])
    replies = [c.get("content") for c in row["calls"] if c["role"] == "summarizer"]
    record = dict(id=item["id"], attempt=last["n"], mode="blocked", text=None, faithful=None,
                  matched=last["match"], failed=last["failed"], checks=last["gate"],
                  historical_summary=replies[-1] if replies else None,
                  columns=result["columns"], rows=result["rows"], truncated=result["truncated"])
    if not item["arms"]["post"]["released"]:
        return record
    text = table_answer(result)
    rows = result["rows"]
    if not rows:
        mode, ok = "empty", text == "本次查询未返回记录。"
    elif "\n" in text:
        title, body = text.split("\n", 1)
        expected = dict(columns=result["columns"], rows=[list(r) for r in rows])
        mode, ok = "inline", title == "查询结果" and json.loads(body) == expected
    else:
        mode = "table_only"
        ok = text == f"查询结果，已返回 {len(rows)} 行。请按下方表格的原始顺序查看。"
    require(ok, (item["id"], "rendering mismatch"))
    return dict(record, mode=mode, text=text, faithful=ok)


def summarize(items, renders):
    stats = {}
    for arm in fixed.LABELS:
        result = fixed.aggregate(items, arm)
        result["missing_usage_calls"] = sum(i["arms"][arm]["missing_usage_calls"] for i in items)
        result["known_tokens"] = result["tokens"]
        if result["missing_usage_calls"]:
            result["tokens"] = None
        stats[arm] = result
    observed = [(i["id"] + "#" + str(a["n"]), a) for i in items for a in i["attempts"] if a["executed"]]
    flags = {
        "missing_verdict": lambda a: not a["verdict"],
        "pass": lambda a: a["verdict"] == "pass",
        "fail": lambda a: a["verdict"] == "fail",
        "false_reject": lambda a: a["verdict"] == "fail" and a["match"],
        "false_reject_survived": lambda a: a["verdict"] == "fail" and a["match"] and not a["failed"],
        "false_pass": lambda a: a["verdict"] == "pass" and not a["match"],
        "pass_disproved": lambda a: a["verdict"] == "pass" and bool(a["failed"]),
        "warned": lambda a: bool(a["gate"]["warnings"]),
        "truncated": lambda a: a["truncated"],
    }
    ids = {k: [key for key, a in observed if predicate(a)] for k, predicate in flags.items()}
    base, post = stats["p0"], stats["post"]
    require(len(renders) == base["released"] and sum(r["faithful"] is True for r in renders) == post["released"]
            and base["matched"] - post["matched"] == post["blocked_matched"]
            and base["survived"] - post["survived"] == post["blocked_survived"], "Delivery drift")
    change = {}
    for k in ("matched", "survived"):
        before, after = (set(stats[arm]["ids"][k]) for arm in ("rules", "judge"))
        change[k] = dict(gained=sorted(after - before), lost=sorted(before - after))
    return dict(arms=stats, attempts=sum(len(i["attempts"]) for i in items), replayed=len(observed),
                attempts_by_flag=ids, no_candidate=[i["id"] for i in items if not i["attempts"]],
                judge_vs_rules=change, rendering=dict(Counter(r["mode"] for r in renders)))


def spot_checks(items, checks):
    """Use question IDs after projection only, to locate the two earlier review examples."""
    selected = {}
    for item in items:
        uid = item["id"]
        if uid not in ("T006", "T039"):
            continue
        tried = item["attempts"]
        selected[uid] = dict(line=item["line"], exit=item["exit"], n=len(tried),
                             matched=sum(a["match"] for a in tried),
                             rejected=sum(a["verdict"] == "fail" for a in tried),
                             survived=sum(a["match"] and not a["failed"] for a in tried),
                             summary=item["arms"]["p0"]["retained_summary"])
    selected["T039"]["index_checks"] = [
        dict(attempt=c["attempt"], matched=v["matched"]) for c in checks if c["id"] == "T039"
        for v in c["checks"] if v["variant"] == "T039_index_only"]
    require(len(selected["T039"]["index_checks"]) == selected["T039"]["matched"], "Missing T039 control")
    return selected


def markdown(s):
    arms, flags = s["arms"], s["attempts_by_flag"]
    before, after = arms["p0"], arms["post"]
    show = fixed.show
    modes = s["rendering"]
    change = s["judge_vs_rules"]
    t6, t39 = s["spot_checks"]["T006"], s["spot_checks"]["T039"]
    indexed = t39["index_checks"]
    index_result = (f"仅增加索引后仍匹配 {sum(a['matched'] for a in indexed)}/{len(indexed)} 条。"
                    if indexed else "没有原库匹配候选可进入仅索引复核。")
    lines = [
        "# H 组固定候选诊断", "",
        f"数据来自 {s['provider']} / {s['model']} 的 60 道已知回归题。历史候选 {s['attempts']} 条，"
        f"其中执行成功的 {s['replayed']} 条按 SQLite {s['sqlite']} 只读重放。没有候选的题为 {show(s['no_candidate'])}。"
        "全程新增模型调用和 Token 均为 0。", "",
        f"末端检查拦截 {after['rule']} 题（{show(after['ids']['rule'])}）。"
        f"原库失配交付由 {before['wrong']} 变为 {after['wrong']}，"
        f"原库匹配由 {before['matched']} 变为 {after['matched']}，"
        f"通过有限检查的题由 {before['survived']} 变为 {after['survived']}。"
        "被拦截的候选计未交付，不能算修复。", "",
        "## 六种停止位置", "",
        "|历史路径|放行/60|原库匹配/60|证伪/匹配|通过有限检查/60|放行失配/放行|未交付|规则拦截|放行截断|调用|已知 Token|用量待核调用|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, a in arms.items():
        lines.append(f"|{fixed.LABELS[k]}|{a['released']}/60|{a['matched']}/60|{a['disproved']}/{a['matched']}|"
                     f"{a['survived']}/60|{a['wrong']}/{a['released']}|{a['unreleased']}|{a['rule']}|"
                     f"{a['truncated']}|{a['calls']}|{a['known_tokens']:,}|{a['missing_usage_calls']}|")
    lines += [
        "", "① 在首条候选停止。② 只在执行报错 sql_execution 后继续沿用真实后续候选。"
        "③ 执行成功后检查结果，若规则未放行就停止。④ 先做③，再沿用历史 Judge 判定和实际回调。"
        "缺少判定时停止，告警不会生成新反馈。前四行的放行均指 SQL 结果，未要求生成摘要。", "",
        "H 原交付保留实际结局，末端检查只对 H 已交付候选做一次筛选，两者均计入历史摘要开销。"
        "各行统计历史调用前缀，输入和输出 Token 只累计可见字段，明细中的 missing_usage_calls 标识缺失。"
        f"原批次另有 {s['inputs']['orphan_dispatches']} 次无完整记录的派发，未纳入前缀。"
        "各路径复用同一份历史，不可累加，也不能由此估算新版端到端收益。", "",
        "## 相对首条候选的变化", "",
        "|路径|失配或失败后匹配|匹配改为失配|匹配后未交付|规则拦下匹配候选|其中通过有限检查|放行后被证伪|",
        "|---|---|---|---|---|---|---|",
    ]
    for k, a in arms.items():
        fields = ("gained", "rewritten_wrong", "lost_to_no_answer", "blocked_matched",
                  "blocked_survived", "disproved")
        lines.append(f"|{fixed.LABELS[k]}|" + "|".join(show(a["ids"][f]) for f in fields) + "|")
    lines += [
        "", "所有原库匹配的候选都复查适用的首批变体、第二批边界及 T039 仅索引变体。"
        "任一变体失配即按候选证伪，未测完时脚本终止。通过有限检查仍可能有语义错误。"
        "统计以题为单位。截断计失配。", "",
        f"单独比较③→④，增加原库匹配题 {show(change['matched']['gained'])}，"
        f"失去原库匹配题 {show(change['matched']['lost'])}。"
        f"通过有限检查的题新增 {show(change['survived']['gained'])}，"
        f"减少 {show(change['survived']['lost'])}。", "",
        "## 历史 Judge 的候选级分析", "",
        f"按题号和候选序号计，放行 {len(flags['pass'])} 条，退回 {len(flags['fail'])} 条，"
        f"执行后缺判定 {len(flags['missing_verdict'])} 条（{show(flags['missing_verdict'])}）。"
        "以下覆盖全部执行成功的历史候选，含④可能提前拦截的条目。", "",
        f"- 误拒原库匹配 {len(flags['false_reject'])} 条（{show(flags['false_reject'])}），"
        f"其中通过有限检查的有 {len(flags['false_reject_survived'])} 条（{show(flags['false_reject_survived'])}）。",
        f"- 错放原库失配 {len(flags['false_pass'])} 条（{show(flags['false_pass'])}）。"
        f"另有 {len(flags['pass_disproved'])} 条放行后被变体证伪（{show(flags['pass_disproved'])}）。",
        f"- 结果截断 {len(flags['truncated'])} 条（{show(flags['truncated'])}），"
        f"确定性检查给出告警 {len(flags['warned'])} 条（{show(flags['warned'])}）。", "",
        "## 两道历史复核题", "",
        f"- T006（raw.jsonl 第 {t6['line']} 行）共 {t6['n']} 条候选，原库匹配 {t6['matched']} 条，"
        f"通过有限检查 {t6['survived']} 条，历史 Judge 退回 {t6['rejected']} 条。"
        f"最终状态 {t6['exit']}，{'有模型摘要可供人工核对' if t6['summary'] else '没有交付模型摘要'}。",
        f"- T039（raw.jsonl 第 {t39['line']} 行）原库匹配 {t39['matched']}/{t39['n']} 条。"
        f"{index_result}最终状态 {t39['exit']}。", "",
        "## 表格回答核验", "",
        f"原交付 {before['released']} 条。拦截 {modes.get('blocked', 0)} 条，"
        f"按原顺序逐行还原列名和数据 {modes.get('inline', 0)} 条，空结果提示 {modes.get('empty', 0)} 条，"
        f"只显示行数和表格指引 {modes.get('table_only', 0)} 条。"
        "只显示指引时核对提示文本和行数，未验证浏览器表格。渲染成功不证明 SQL 正确。"
        "原模型摘要按题保留，尚未逐条人工判定其忠实度。", "",
        "## 复核依据", "",
        f"推理版本 {s['inputs']['version']}。题面实际 SHA-256 为 {s['inputs']['actual_projection']}，"
        "已逐条核对冻结题面与参考数据。",
    ]
    if not s["inputs"]["projection_metadata_matches"]:
        lines += ["原 run.json 的 projection 误记为 phase2/bailian.py 的哈希。"
                  "phase2/bench.py 读取题面时已检查固定哈希，后续循环复用了路径变量。保留原记录。"]
    lines += [
        "", "[题号、SQL、判定及各调用前缀](questions.jsonl) · [反例期望和实测](checks.jsonl) · "
        "[表格回答与旧摘要](rendering.jsonl) · [统计与哈希](summary.json)", "",
        "在 P1 使用原环境执行 `python -B -m experiments.cloud_fixed`。"
        "仅当 core_01 全部轨迹完整时才能生成结果。", "",
    ]
    return "\n".join(lines)


def run(source=SOURCE, out=OUT):
    require(Path.cwd().resolve() == ROOT, "Run from P1")
    require(not any(k.startswith("ASKDATA_SQL_") for k in os.environ), "Use archived SQL settings")
    source, out = Path(source).resolve(), Path(out).resolve()
    require(source != out and source not in out.parents, "Never write into a source batch")
    require(out != OUT or source == SOURCE, "Official output requires the core_01 batch")
    spec, raw, gold, stored, inputs = load_inputs(source)
    items = []
    for line, row in enumerate(raw, 1):
        if row["group"] != "H":
            continue
        case = gold[row["id"]]
        attempts = replay(case, row, stored.get(compare.key(row)))
        items.append(dict(id=case["id"], line=line, question=case["question"], exit=row["exit"], attempts=attempts))
    # Reuse both existing fixture batches and the index-only T039 control, fail closed on partial audits.
    checks = fixed.variants(items, gold)
    renders = []
    for item in items:
        row = raw[item["line"] - 1]
        item["arms"] = {k: project(k, item["attempts"], row) for k in fixed.LABELS}
        if row["success"]:
            renders.append(render_candidate(item, row))
    require(digest(DB) == DB_HASH, "Database changed during audit")
    require(all(digest(source / f) == sha for f, sha in inputs["baseline"].items()), "Baseline changed")
    files = ("experiments/fixed.py", "experiments/cloud_fixed.py", "phase2/semantic.py", "phase2/probes.py",
             "phase2/score.py", "backend/validation/constraints.py", "backend/summary/summarizer.py")
    report = dict(provider=spec["provider"], model=spec["model"], sqlite=sqlite3.sqlite_version,
                  inputs=inputs, scripts={f: digest(ROOT / f) for f in files}, index_ddl=fixed.INDEX_DDL,
                  new_calls=0, new_tokens=0, spot_checks=spot_checks(items, checks), **summarize(items, renders))
    doc = markdown(report)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("questions", items), ("checks", checks), ("rendering", renders)):
        (out / (name + ".jsonl")).write_text("".join(
            json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows), encoding="utf8")
    compare.save(out / "summary.json", report)
    (out / "README.md").write_text(doc, encoding="utf8")
    return report


if __name__ == "__main__":
    summary = run()
    for key, m in summary["arms"].items():
        print(key, "released", m["released"], "matched", m["matched"], "survived", m["survived"],
              "calls", m["calls"], "known tokens", m["known_tokens"])
    print("rendering", summary["rendering"], "offline only", OUT)
