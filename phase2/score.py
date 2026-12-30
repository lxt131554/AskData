"""Score saved P0 traces offline. Usage: python -m phase2.score phase2/runs/NAME"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from backend.sql.sql_executor import execute_sql
from evaluation.common import cases, matches


STRATA = {
    "all": lambda count: True,
    "single": lambda count: count == 1,
    "join": lambda count: count >= 2,
    "multihop": lambda count: count >= 3,
}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _tokens(calls, key):
    observed = [c[key] for c in calls if c.get(key) is not None]
    if any(type(n) is not int or n < 0 for n in observed):
        raise ValueError(f"Invalid {key}")
    missing = len(calls) - len(observed)
    return {key: None if missing else sum(observed), "known_" + key: sum(observed),
            "missing_" + key: missing}


def _replay(case, attempt):
    # Never reclassify a timeout/rejection as a success based on a later run.
    executed = attempt["executed"]
    verdict = attempt.get("verdict")
    if type(executed) is not bool or verdict not in ("pass", "fail", None):
        raise ValueError(f"Invalid attempt for {case['id']}")
    if executed and not attempt.get("sql"):
        raise ValueError(f"Executed SQL missing for {case['id']}")
    result = execute_sql(attempt["sql"]) if executed else None
    truncated = bool(attempt.get("truncated"))
    matched = executed and not truncated and matches(case, result)
    return dict(executed=executed, verdict=verdict, matched=matched, truncated=truncated,
                replay_error=(result.get("error_code") or "failed")
                if executed and not result["success"] else None,
                truncation_changed=executed and result["success"]
                and truncated != bool(result.get("truncated")))


def score_one(case, row):
    """Keep labels and expected rows on the offline side of the inference boundary."""
    if type(row["success"]) is not bool or not math.isfinite(row["ms"]) or row["ms"] < 0:
        raise ValueError(f"Invalid status or latency for {row['id']}")
    attempts = row["attempts"]
    events = [_replay(case, a) for a in attempts]
    accepted = row["success"]
    first = bool(events and events[0]["matched"])
    final = bool(accepted and events and events[-1]["matched"])
    last_executed = bool(events and events[-1]["executed"])
    judged = [a for a in events if a["verdict"]]
    passed = [a for a in judged if a["verdict"] == "pass"]
    wrong_judged = sum(not a["matched"] for a in judged)
    wrong_passed = sum(not a["matched"] for a in passed)

    graph = row["schemas"][0] if row["schemas"] else {}
    gold, actual = set(case["tables"]), set(graph.get("tables", []))
    hits = len(actual & gold)
    calls = row["calls"]
    return dict(
        id=row["id"], group=row["group"], difficulty=case["difficulty"],
        ms=row["ms"], exit=row["exit"], accepted=accepted,
        sql=attempts[-1]["sql"] if accepted and attempts else "",
        first=first, final=final, first_executed=bool(events and events[0]["executed"]),
        any_executed=any(a["executed"] for a in events), last_executed=last_executed,
        accepted_executed=accepted and last_executed,
        attempts=len(events), outcomes=events, retried=len(events) >= 2,
        fixed=not first and final, lost=first and not final,
        judged=len(judged), passed=len(passed), wrong_judged=wrong_judged,
        wrong_passed=wrong_passed, false_rejects=sum(
            a["matched"] and a["verdict"] == "fail" for a in judged),
        required_tables=len(gold), tables=len(actual), missing_tables=sorted(gold - actual),
        extra_tables=sorted(actual - gold), all_tables=gold <= actual,
        table_precision=hits / max(1, len(actual)), table_recall=hits / len(gold),
        table_f1=2 * hits / (len(actual) + len(gold)), schema_bytes=graph.get("bytes", 0),
        schema_missing=not row["schemas"], bridge=graph.get("bridge", []),
        calls=len(calls), roles=dict(Counter(c["role"] for c in calls)),
        **_tokens(calls, "input_tokens"), **_tokens(calls, "output_tokens"),
    )


def aggregate(rows, expected):
    n = len(rows)
    times = sorted(r["ms"] for r in rows)

    def total(key):
        return sum(r[key] for r in rows)

    def count_if(*keys):
        return sum(all(r[k] for k in keys) for r in rows)

    def nearest(percent):
        return times[math.ceil(percent * n / 100) - 1] if n else None

    roles = Counter()
    for r in rows:
        roles.update(r["roles"])
    report = dict(n=n, expected=expected, complete=n == expected, roles=dict(roles),
                  exits=dict(Counter(r["exit"] for r in rows)),
                  p50_ms=nearest(50), p95_ms=nearest(95), p99_ms=nearest(99))
    for key in ("first", "final", "first_executed", "any_executed", "last_executed",
                "accepted", "accepted_executed", "all_tables", "retried"):
        report[key] = total(key)
        report[key + "_rate"] = ratio(total(key), n)
    for key in ("calls", "attempts", "tables", "schema_bytes"):
        report[key] = total(key)
        report["mean_" + key] = ratio(total(key), n)
    for key in ("table_recall", "table_precision", "table_f1"):
        report[key] = ratio(total(key), n)
    for key in ("input_tokens", "output_tokens"):
        missing = total("missing_" + key)
        report["missing_" + key] = missing
        report["known_" + key] = total("known_" + key)
        report[key] = None if missing else total(key)
        report["mean_" + key] = None if missing else ratio(total(key), n)

    for key in ("schema_missing", "fixed", "lost", "judged", "passed", "wrong_judged",
                "wrong_passed", "false_rejects"):
        report[key] = total(key)
    eligible = total("retried") - count_if("retried", "first")
    net = total("fixed") - total("lost")
    events = [a for r in rows for a in r["outcomes"]]
    report.update(
        no_attempt=sum(not r["attempts"] for r in rows),
        replay_errors=sum(a["replay_error"] is not None for a in events),
        truncation_changes=sum(a["truncation_changed"] for a in events),
        truncated=sum(a["truncated"] for a in events),
        accepted_wrong=total("accepted") - total("final"),
        repaired_from_wrong=eligible, repair_rate=ratio(total("fixed"), eligible),
        recovery_rate=ratio(total("fixed"), n - total("first")),
        retried_final=count_if("retried", "final"), lost_after_retry=count_if("retried", "lost"),
        net=net, net_rate=ratio(net, n),
        wrong_passed_of_wrong=ratio(total("wrong_passed"), total("wrong_judged")),
        wrong_passed_of_passed=ratio(total("wrong_passed"), total("passed")),
        wrong_passed_questions=count_if("wrong_passed"),
        wrong_judged_questions=count_if("wrong_judged"), passed_questions=count_if("passed"),
    )
    return report


def _pct(value):
    return f"{value:.2%}" if value is not None else "—"


def _num(value):
    return f"{value:.2f}" if value is not None else "—"


def _tokens_text(row, key):
    return (str(row[key]) if row[key] is not None else
            f"已知 {row['known_' + key]}，缺 {row['missing_' + key]} 次")


def summary(report):
    state = "全部完成" if report["complete"] else "部分进度，禁止视为完整基线"
    lines = [
        "# AskData 离线评分", "",
        f"{report['provider']} / {report['model']} · {report['split']} · "
        f"已运行 {report['n']}/{report['expected']} 个组题组合 · {state}", "",
        "## 结果与执行", "",
        "|组|已跑/计划|首答匹配|最终匹配|首条执行|曾执行|末条执行|接受且执行|无 SQL|放行但未匹配|",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    groups = {g: data["all"] for g, data in report["groups"].items()}
    for group, r in groups.items():
        lines.append(f"|{group}|{r['n']}/{r['expected']}|{r['first']} ({_pct(r['first_rate'])})|"
                     f"{r['final']} ({_pct(r['final_rate'])})|{_pct(r['first_executed_rate'])}|"
                     f"{_pct(r['any_executed_rate'])}|{_pct(r['last_executed_rate'])}|"
                     f"{_pct(r['accepted_executed_rate'])}|{r['no_attempt']}|{r['accepted_wrong']}|")
    lines += [
        "", "每条已记录请求均进入分母，含超时、拒绝和无 SQL。未跑的组题组合单独保留。"
        "执行看运行日志，末条可被拒绝。首答匹配看首条 SQL，最终匹配要求系统接受末条 SQL。"
        "使用原库只读回放，按题目要求比较有序结果或含重复行的多重集，浮点保留六位小数。"
        "截断与回放失败不记匹配。结果相同不能证明语义等价。", "",
        "## 首次检索与分层结果", "",
        "|组|所需表数|已跑/计划|最终匹配|召回|精度|F1|完整覆盖|平均表数|平均字节|缺图|",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for group, data in report["groups"].items():
        for key, label in (("all", "全部"), ("single", "1"), ("join", "≥2"), ("multihop", "≥3")):
            r = data[key]
            lines.append(f"|{group}|{label}|{r['n']}/{r['expected']}|{_pct(r['final_rate'])}|"
                         f"{_pct(r['table_recall'])}|{_pct(r['table_precision'])}|{_pct(r['table_f1'])}|"
                         f"{_pct(r['all_tables_rate'])}|{_num(r['mean_tables'])}|"
                         f"{_num(r['mean_schema_bytes'])}|{r['schema_missing']}|")
    lines += [
        "", "表名去重后逐题计算再取宏平均。无图按空集与零字节计。≥3 是 ≥2 的子集，分层不可相加。", "",
        "## 调用与耗时", "",
        "|组|总调用|平均调用|输入 Token|输出 Token|P50 ms|P95 ms|P99 ms|回放失败|截断状态变化|",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for group, r in groups.items():
        lines.append(f"|{group}|{r['calls']}|{_num(r['mean_calls'])}|{_tokens_text(r, 'input_tokens')}|"
                     f"{_tokens_text(r, 'output_tokens')}|{_num(r['p50_ms'])}|{_num(r['p95_ms'])}|"
                     f"{_num(r['p99_ms'])}|{r['replay_errors']}|{r['truncation_changes']}|")
    lines += [
        "", "耗时取原始端到端记录，分位数取升序第 ⌈p × n⌉ 项。Token 缺失时仅列已知小计和缺失调用数。"
        "发生回放失败或截断状态变化时，先核查逐题 outcomes 与运行环境。", "",
        "## 修复和校验", "",
        "|组|重试题|修对/首错且重试|修复成功率|首对终错|净增题|匹配率变化|错放/误答判定|错放/放行|误拒次数|",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for group, r in groups.items():
        lines.append(f"|{group}|{r['retried']}|{r['fixed']}/{r['repaired_from_wrong']}|"
                     f"{_pct(r['repair_rate'])}|{r['lost']}|{r['net']}|{_pct(r['net_rate'])}|"
                     f"{r['wrong_passed']}/{r['wrong_judged']} ({_pct(r['wrong_passed_of_wrong'])})|"
                     f"{r['wrong_passed']}/{r['passed']} ({_pct(r['wrong_passed_of_passed'])})|"
                     f"{r['false_rejects']}|")
    lines += [
        "", "重试指至少两条 SQL 尝试。修对要求首条未匹配、最终接受且匹配。"
        "首对终错含首条正确但被拒绝或超时，净增为修对减首对终错，变化为净增除以已跑题数。"
        "这描述系统内首末差异，不能单独归因给任一组件。"
        "校验按日志中显式 pass/fail 的尝试次数计数，错放指不匹配却被判 pass。"
        "无分母以 — 标记。语义审核和费用另行核验。", "",
    ]
    return "\n".join(lines)


def score_run(directory):
    directory = Path(directory)
    run = json.loads((directory / "run.json").read_text(encoding="utf-8-sig"))
    groups, ids, split = run["groups"], run["ids"], run["split"]
    if split not in ("dev", "test") or not groups or not ids:
        raise ValueError("Expected a dev/test run with non-empty groups and ids")
    if len(set(groups)) != len(groups) or len(set(ids)) != len(ids):
        raise ValueError("Duplicate groups or ids in run.json")
    gold = {c["id"]: c for c in cases(split)}
    if set(ids) - gold.keys():
        raise ValueError("Unknown case id or wrong split in run.json")
    planned = {(g, i) for g in groups for i in ids}
    raw_file = directory / "raw.jsonl"
    lines = raw_file.read_text(encoding="utf-8-sig").splitlines() if raw_file.exists() else []
    traces = {}
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["group"], row["id"])
        if key not in planned:
            raise ValueError(f"Unplanned group/id: {key}")
        if key in traces:
            raise ValueError(f"Duplicate group/id: {key}")
        traces[key] = row
    scores = [score_one(gold[row["id"]], row) for row in traces.values()]
    report = dict(split=split, provider=run["provider"], model=run["model"], n=len(scores),
                  expected=len(planned), complete=len(scores) == len(planned), groups={},
                  missing={g: [i for i in ids if (g, i) not in traces] for g in groups})
    for group in groups:
        group_rows = [r for r in scores if r["group"] == group]
        report["groups"][group] = {
            label: aggregate([r for r in group_rows if include(r["required_tables"])],
                             sum(include(len(set(gold[i]["tables"]))) for i in ids))
            for label, include in STRATA.items()
        }
    details = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in scores)
    metrics = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    markdown = summary(report)
    for filename, content in (("scores.jsonl", details), ("metrics.json", metrics),
                              ("summary.md", markdown)):
        (directory / filename).write_text(content, encoding="utf-8")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    result = score_run(args.directory)
    print(f"{args.directory}: {result['n']}/{result['expected']}")
