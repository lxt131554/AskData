"""Offline checks of two completed DashScope batches. No inference or writes to inputs.

From P1 with the primary Python: python -B -m experiments.cloud_counter [--bfs]
The second interpreter needs only the standard library. Run phase2.compare first.
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.engine_review import (
    ROOT, ATTACHMENT, ATTACHMENT_HASH, cents, digest, fixture, money, query_plan,
    read_json, require, write_json,
)
from review_inputs.AskData_P0_replay import HASH, INDEX_DDL, norm

PRIMARY, SECONDARY = "3.40.1", "3.55.0"
SECOND_PYTHON = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
CLOUD = ROOT / "evidence/dashscope"
OUT = ROOT / "evidence/cloud_review/counter"
DB, DATA = "data/chinook.db", "evaluation/data/cases.jsonl"
# Only the T039 index check is added to the original two suites. T028 mirrors
# phase2.probes, while the extra T014 perturbation is diagnostic only.
TIES = {
    "T014": (
        "UPDATE InvoiceLine SET Quantity=3 WHERE InvoiceLineId IN (89,150,267)",
        "UPDATE Invoice SET Total=(SELECT ROUND(SUM(UnitPrice * Quantity),2) FROM InvoiceLine "
        "WHERE InvoiceLine.InvoiceId=Invoice.InvoiceId) WHERE InvoiceId IN (18,27,50)",
    ),
    "T028": (
        "UPDATE InvoiceLine SET Quantity=450 WHERE InvoiceLineId=2239",
        "UPDATE Invoice SET Total=(SELECT ROUND(SUM(UnitPrice * Quantity),2) FROM InvoiceLine "
        "WHERE InvoiceId=411) WHERE InvoiceId=411",
    ),
}


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def inputs():
    require(digest(ATTACHMENT.read_bytes()) == ATTACHMENT_HASH, "review helper changed")
    for name in (DB, DATA):
        require(digest((ROOT / name).read_bytes()) == HASH[name], name + " changed")
    cases = {c["id"]: c for c in jsonl(ROOT / DATA) if c["split"] == "test"}
    require(len(cases) == 60, "test set incomplete")
    return cases


def equality(left, right):
    """Preserve duplicate counts; keep numeric rounding separate from ranking rules."""
    a, b = (norm(rows, {"ordered": True}) for rows in (left, right))
    return dict(ordered_equal=a == b, multiset_equal=Counter(a) == Counter(b))


def candidate(db, job, case, expected, functions):
    """Only replay previously executed SELECTs. Limit rows and time on every copy."""
    def allow(action, name, fn, schema, source):
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (fn or "").lower() in functions:
            return sqlite3.SQLITE_OK
        if (action == sqlite3.SQLITE_READ and schema in (None, "main")
                and not (name or "").lower().startswith("sqlite_")):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    end = time.monotonic() + 5
    db.set_progress_handler(lambda: time.monotonic() >= end, 1000)
    db.set_authorizer(allow)
    try:
        rows = [list(row) for row in db.execute(job["sql"]).fetchmany(101)]
        require(len(json.dumps(rows, allow_nan=False, ensure_ascii=False).encode()) < 2**21,
                "replay payload limit")
        eq = equality(rows, expected)
        matched = eq["ordered_equal" if case["ordered"] else "multiset_equal"]
        result = dict(rows=rows, **eq, truncated=len(rows) > 100,
                      matched=None if len(rows) > 100 or job["truncated"] else matched)
        if case["id"] == "T039":
            result["plan"] = query_plan(db, job["sql"])
        return result
    except (sqlite3.Error, ValueError, TypeError, OverflowError) as ex:
        return dict(rows=None, error=type(ex).__name__, matched=None)
    finally:
        db.set_authorizer(lambda *_: sqlite3.SQLITE_OK)  # None denies reads on Python 3.10
        db.set_progress_handler(None, 0)


def control(db, case, modified=False):
    uid, sql = case["id"], case["sql"]
    rows = [list(row) for row in db.execute(sql)]
    if not modified:
        require(norm(rows, case) == norm(case["expected"], case), uid + " reference changed")
    result = dict(sql=sql, rows=rows)
    if uid in TIES:
        oracle = cents(db, uid)
        require([r[:-1] + [money(r[-1])] for r in rows] == oracle["top"], uid + " cents mismatch")
        result["oracle"] = oracle
        if modified:
            if uid == "T014":
                cents(db, "T028")  # also verify each changed invoice against its lines
                require(oracle["ranked"][1:4] == [(31, 3960), (32, 3960), (33, 3960)], "Canada tie")
            else:
                require(oracle["ranked"][:2] == [("Latin", 82665), ("Rock", 82665)], "genre tie")
    if uid == "T039":
        result["plan"] = query_plan(db, sql)
    return result


def engine(payload):
    cases, jobs, functions = inputs(), payload["jobs"], set(payload["functions"])
    results, controls = {}, {}
    with closing(sqlite3.connect((ROOT / DB).as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        for uid, case in cases.items():
            original = control(db, case)
            selected = [j for j in jobs if j["id"] == uid]
            for job in selected:
                results[job["key"]] = {"original": candidate(db, job, case, original["rows"], functions)}
            if uid not in TIES and uid != "T039":
                continue
            statements = INDEX_DDL if uid == "T039" else TIES[uid]
            with fixture(db, statements) as changed:
                variant = control(changed, case, uid in TIES)
                controls[uid] = dict(original=original, statements=statements, variant=variant)
                for job in selected:
                    results[job["key"]]["variant"] = candidate(changed, job, case, variant["rows"], functions)
    require(digest((ROOT / DB).read_bytes()) == HASH[DB], "database changed")
    return dict(sqlite=sqlite3.sqlite_version, python=sys.version.split()[0], controls=controls, results=results)


def keyed(rows, allowed):
    out = {}
    for row in rows:
        key = row["id"], row["group"]
        require(key in allowed and key not in out, ("duplicate or unexpected evidence", key))
        out[key] = row
    require(out.keys() == allowed, "incomplete evidence")
    return out


def checks(cases, base, extra, expected):
    from phase2.probes import SCENARIOS
    from phase2.semantic import VARIANTS

    rows = keyed(base, expected.keys())
    late = {}
    scenarios = set()
    for item in extra:
        uid = item["id"]
        require(uid in SCENARIOS and uid not in scenarios, "invalid second batch")
        scenarios.add(uid)
        require(item["fixture"] == list(SCENARIOS[uid][1]), "changed second batch")
        for r in item["details"]:
            k = r["id"], r["group"]
            require(k not in late and k in rows and k[0] == uid and rows[k]["final"]
                    and r["sql"] == rows[k]["sql"], "stale second batch")
            late[k] = r["checks"]
    audit = {}
    for k, row in rows.items():
        uid = k[0]
        matched, sql = expected[k]
        require(row["final"] is matched and (not matched or row["sql"] == sql), ("stale check", k))
        if not matched:
            require(not row["checks"], ("invalid checks", k))
            audit[k] = {}
            continue
        wanted = [label for label, target, _ in VARIANTS if target in (None, uid)]
        if cases[uid]["ordered"]:
            wanted.append("reverse")
        if uid in SCENARIOS:
            wanted.append("post_" + uid)
        # Missing or inconclusive probes must not silently become successes.
        values = dict.fromkeys(wanted)
        seen = set()
        for c in row["checks"] + late.get(k, []):
            name = c["variant"]
            require(name in values and name not in seen, ("invalid variant", k, name))
            seen.add(name)
            if c["matched"] is not None:
                require(not c["truncated"] and not c["error"] and c["matched"] is (
                    norm(c["actual"], cases[uid]) == norm(c["expected"], cases[uid])
                ), ("inconsistent probe rows", k, name))
            values[name] = c["matched"]
        audit[k] = values
    return audit


def load_batch(folder, groups, cases):
    names = ["run.json", "raw.jsonl", "scores.jsonl", "first_checks.json", "semantic.jsonl", "probes.json"]
    if (folder / "comparison.json").exists():
        names.append("comparison.json")
    hashes = {name: digest((folder / name).read_bytes()) for name in names}
    spec = read_json(folder / "run.json")
    require(spec["ids"] == list(cases) and spec["split"] == "test" and spec["sqlite"] == PRIMARY
            and spec["db"] == HASH[DB] and sorted(spec["groups"]) == sorted(groups), "wrong batch")
    if "comparison.json" in hashes:
        integrity = read_json(folder / "comparison.json")["integrity"]
        require(integrity["raw_hash"] == hashes["raw.jsonl"] and integrity["version"] == spec["version"],
                "stale comparison")
    planned = {(i, g) for i in cases for g in groups}
    raw, scores = (keyed(jsonl(folder / name), planned) for name in ("raw.jsonl", "scores.jsonl"))
    rows, jobs, first, final = {}, [], {}, {}
    for line, (k, trace) in enumerate(raw.items(), 1):
        s, attempts = scores[k], trace["attempts"]
        uid, g = k
        require(trace["version"] == spec["version"] and trace["success"] is s["accepted"]
                and len(attempts) == len(s["outcomes"]), ("stale score", k))
        require(s["first"] is bool(attempts and s["outcomes"][0]["matched"]) and
                s["final"] is bool(s["accepted"] and attempts and s["outcomes"][-1]["matched"])
                and s["sql"] == (attempts[-1]["sql"] if attempts and s["accepted"] else ""),
                ("wrong endpoints", k))
        keys = []
        for n, (a, b) in enumerate(zip(attempts, s["outcomes"]), 1):
            require(a["executed"] is b["executed"] and a["truncated"] is b["truncated"]
                    and (a["executed"] or not b["matched"]), ("wrong attempt", k, n))
            key = f"{uid}/{g}/{n}"
            keys.append(key)
            if a["executed"]:
                jobs.append(dict(key=key, id=uid, group=g, attempt=n, sql=a["sql"], truncated=a["truncated"],
                                 archived_match=b["matched"], source=folder.name, line=line))
        first[k] = s["first"], attempts[0]["sql"] if attempts else ""
        final[k] = s["final"], s["sql"]
        calls = trace["calls"]
        rows[k] = dict(id=uid, group=g, source=folder.name, line=line, keys=keys,
                       first_match=s["first"], final_match=s["final"], accepted=s["accepted"],
                       exit=trace["exit"], first_error=attempts[0]["error"] if attempts else "no_sql",
                       first_verdict=attempts[0]["verdict"] if attempts else None,
                       attempts=len(attempts), calls=len(calls),
                       tokens_known=sum((c.get("input_tokens") or 0) + (c.get("output_tokens") or 0) for c in calls),
                       missing_usage=sum(c.get("input_tokens") is None or c.get("output_tokens") is None for c in calls))
    early = read_json(folder / "first_checks.json")
    first_checks = checks(cases, early["base"], early["extra"], first)
    final_checks = checks(cases, jsonl(folder / "semantic.jsonl"), read_json(folder / "probes.json"), final)
    for k, row in rows.items():
        row.update(first_checks=first_checks[k], final_checks=final_checks[k])
    meta = {name: spec[name] for name in ("provider", "model", "version", "groups", "sqlite")}
    meta["sha256"] = hashes
    return rows, jobs, meta


def status(matched, checks):
    if not matched:
        return "not_matched"
    if False in checks.values():
        return "disproved"
    return "untested" if not checks or None in checks.values() else "survived"


def movement(start, finish):
    if start == finish:
        return "both" if finish else "neither"
    return "gain" if finish else "loss"


def compare_attempts(jobs, cases, reviews):
    output = {}
    for job in jobs:
        key, uid = job["key"], job["id"]
        pair = {v: review["results"][key] for v, review in reviews.items()}
        diff = {}
        for name in pair[PRIMARY]:
            a, b = (pair[v][name] for v in (PRIMARY, SECONDARY))
            if a["rows"] is None or b["rows"] is None:
                diff[name] = dict(incomplete=True)
            else:
                exact = json.dumps(a["rows"]) == json.dumps(b["rows"])
                diff[name] = dict(**equality(a["rows"], b["rows"]), raw_equal=exact,
                                  match_changed=a["matched"] != b["matched"])
        if uid == "T039":
            for values in pair.values():
                before, after = (values[k]["rows"] for k in ("original", "variant"))
                values["access_change"] = equality(before, after) if None not in (before, after) else None
        output[key] = dict(**job, ordered=cases[uid]["ordered"], engines=pair, cross_engine=diff)
    return output


def annotate(row, attempts):
    keys = row["keys"]
    for tag, pos in (("first", 0), ("final", -1)):
        checks = row[tag + "_checks"]
        matched = row[tag + "_match"]
        attempt = attempts.get(keys[pos]) if keys and (tag == "first" or row["accepted"]) else None
        row[tag + "_secondary"] = (attempt["engines"][SECONDARY]["original"]["matched"]
                                  if attempt else False)
        row[tag + "_two"] = status(matched, checks)
        if matched:
            require(attempt and attempt["archived_match"], ("missing execution", row["id"], tag))
            primary = attempt["engines"][PRIMARY]
            if primary["original"]["matched"] is not True:
                checks["replay_original"] = primary["original"]["matched"]
            if row["id"] == "T039":
                checks["index_T039"] = primary["variant"]["matched"]
            if row["id"] == "T028":
                require(checks["post_T028"] is None or primary["variant"]["matched"] is None or
                        checks["post_T028"] is primary["variant"]["matched"], "T028 tie mismatch")
        row[tag + "_status"] = status(matched, checks)
    row["raw_change"] = movement(row["first_match"], row["final_match"])
    row["checked_change"] = movement(row["first_status"] == "survived", row["final_status"] == "survived")
    row["regenerated_executed"] = len(keys) >= 2 and keys[-1] in attempts
    if row["raw_change"] == "gain" and row["regenerated_executed"]:
        row["raw_reason"] = "after_" + (row["first_error"] or "mismatch")
    elif row["raw_change"] == "loss":
        row["raw_reason"] = "delivered_mismatch" if row["accepted"] else "no_delivery"
    else:
        row["raw_reason"] = row["raw_change"]
    if row["checked_change"] == "gain":
        if not row["regenerated_executed"] or row["first_status"] == "untested":
            reason = "unconfirmed_gain"
        elif row["first_error"]:
            reason = "after_" + row["first_error"]
        elif row["first_status"] == "disproved":
            reason = "after_disproved"
        else:
            reason = "after_mismatch"
    elif row["checked_change"] == "loss":
        if not row["accepted"]:
            reason = "no_delivery"
        elif row["final_status"] == "untested":
            reason = "incomplete"
        else:
            reason = "delivered_disproved" if row["final_match"] else "delivered_mismatch"
    else:
        reason = row["checked_change"]
    row["checked_reason"] = reason


def summarize(rows):
    def ids(predicate):
        return sorted(r["id"] for r in rows if predicate(r))

    result = dict(n=len(rows), rejected=ids(lambda r: not r["accepted"]),
                  accepted_wrong=ids(lambda r: r["accepted"] and not r["final_match"]),
                  retried=ids(lambda r: r["attempts"] > 1),
                  calls=sum(r["calls"] for r in rows), tokens_known=sum(r["tokens_known"] for r in rows),
                  missing_usage=sum(r["missing_usage"] for r in rows))
    for tag in ("first", "final"):
        result[tag] = dict(
            matched=ids(lambda r: r[tag + "_match"]),
            secondary_matched=ids(lambda r: r[tag + "_secondary"] is True),
            secondary_incomplete=ids(lambda r: r[tag + "_secondary"] is None),
            previously_survived=ids(lambda r: r[tag + "_two"] == "survived"),
            index_added=ids(lambda r: r[tag + "_two"] == "survived" and
                            r[tag + "_checks"].get("index_T039") is False),
            **{s: ids(lambda r: r[tag + "_status"] == s)
               for s in ("not_matched", "disproved", "untested", "survived")})
    for name in ("raw_change", "checked_change", "raw_reason", "checked_reason"):
        values = {r[name] for r in rows}
        if name.endswith("_change"):
            values.update(("gain", "loss"))
        result[name] = {value: ids(lambda r: r[name] == value) for value in sorted(values)}
    return result


def render(summary, attempts):
    def names(ids):
        return "、".join(ids) or "无"

    lines = [
        "# 两版 SQLite 的 SQL 复核", "",
        f"共 {summary['questions']} 条题组记录，回放 {len(attempts)} 条已执行候选，新增模型调用 0 次。"
        "首条指第一条候选，即使被拒也单独评估。末轮按实际交付计算，拒答不计匹配。"
        "仅复核 SQL，文字回答与费用见原批次。", "",
        "|组|阶段|原库匹配 / 60|前两批保留|索引新增证伪|合计证伪|未完成|三批保留 / 60|3.55.0 原库匹配 / 60|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g, group in summary["groups"].items():
        for tag, title in (("first", "首条"), ("final", "末轮")):
            counts = [len(group[tag][s]) for s in ("matched", "previously_survived", "index_added", "disproved",
                                                  "untested", "survived", "secondary_matched")]
            lines.append(f"|{g}|{title}|" + "|".join(map(str, counts)) + "|")
    lines += ["", "主统计保留 3.40.1 原评分，复用 semantic 与 probes 中逐题适用的检查，追加 T039 的索引副本。"
              "原库匹配题中，任一反例失配即证伪，缺项、检查出错或截断列为未完成，余下列为保留。"
              "保留仅表示有限检查未发现错误。3.55.0 不重算前两批，也不向原评分补分。",
              "", "## 同题首末变化", "",
              "|组|原库新增|原库损失|三批新增|三批损失|末轮未交付|末轮放行后原库失配|",
              "|---|---|---|---|---|---:|---:|"]
    for g, group in summary["groups"].items():
        changes = [names(group[k][s]) for k in ("raw_change", "checked_change") for s in ("gain", "loss")]
        lines.append(f"|{g}|" + "|".join(changes) + f"|{len(group['rejected'])}|{len(group['accepted_wrong'])}|")
    lines += ["", "末轮失去匹配可能源于拒答。三批新增中，仅实际再次生成、执行且首条可定性的候选可作为修复证据。"
              "单次轨迹不能区分各个模块的独立因果贡献。逐题包含首条错误、校验结果与末轮退出原因。", ""]
    labels = {"after_sql_execution": "首条执行报错后新增", "after_mismatch": "首条原库失配后新增",
              "after_disproved": "首条被证伪后保留", "unconfirmed_gain": "新增但无法确认修复",
              "no_delivery": "因末轮未交付而损失", "incomplete": "末轮未完成",
              "delivered_disproved": "末轮交付被证伪", "delivered_mismatch": "末轮交付原库失配"}
    for g, group in summary["groups"].items():
        for field, title in (("raw_reason", "原库"), ("checked_reason", "三批检查后")):
            for reason, ids in group[field].items():
                if reason not in ("both", "neither"):
                    lines.append(f"- {g} 组{title}{labels.get(reason, reason)}的题目为 {names(ids)}。")
        for tag, title in (("first", "首条"), ("final", "末轮")):
            for field, label in (("disproved", "证伪"), ("untested", "未完成"), ("secondary_incomplete", "3.55.0 截断或未完成")):
                if group[tag][field]:
                    lines.append(f"- {g} 组{title}{label}的题目为 {names(group[tag][field])}。")
    lines += ["", "## 跨引擎与边界诊断", "",
              "原库按题意比较有序序列或含重复次数的多重集，浮点数沿用六位小数规则。跨版本同时核对两种比较和未经舍入的返回行。"
              "截断候选只比较最多 101 行的前缀，不认定完整匹配。以下编号依次表示题号、组、候选序号。", ""]
    for label, keys in summary["differences"].items():
        title = {"raw": "原始行数值或次序变化", "ordered": "六位小数后有序行变化",
                 "multiset": "六位小数后多重集变化", "score": "原库候选匹配变化", "failed": "任一引擎重放出错",
                 "variant": "变体候选匹配变化", "truncated": "截断候选",
                 "primary_drift": "主引擎与归档候选判分差异"}[label]
        lines.append(f"- {title}共 {len(keys)} 条，{names(keys)}。")
    lines += ["", "T014 与 T028 使用整数分复算，再按总额降序及客户 ID 或流派名升序取前 5 或 3。"
              "T014 原库已有同分，另让 31、32、33 号客户同为 39.60，仅作诊断。"
              "T028 的 Latin 和 Rock 同为 826.65，沿用第二批变体，未重复计分。"
              "T039 仅变更内存副本的索引和统计信息，记录建索引前后候选及参考 SQL 的执行计划。"
              "单次顺序相同不能证明输出顺序有保证。", "",
              "|候选|3.40.1 原库|3.40.1 变体|3.55.0 原库|3.55.0 变体|",
              "|---|---|---|---|---|"]
    for key, job in sorted(attempts.items()):
        if job["id"] in (*TIES, "T039"):
            def outcome(row):
                if row["matched"] is None:
                    return "未完成"
                if row["matched"]:
                    return "匹配"
                return "仅顺序失配" if row["multiset_equal"] else "多重集失配"
            cells = [outcome(job["engines"][v][k]) for v in (PRIMARY, SECONDARY) for k in ("original", "variant")]
            lines.append(f"|{key}|" + "|".join(cells) + "|")
    lines += ["", "[分组与输入哈希](summary.json) · [逐题归因](questions.jsonl) · [逐次 SQL 和返回行](attempts.jsonl) · "
              "[参考查询、执行计划与整数分复算](fixtures.json)", ""]
    return "\n".join(lines)


def review(batches, second_python, out):
    from backend.sql.policy import _FUNCTIONS

    require(sqlite3.sqlite_version == PRIMARY, "primary Python must use SQLite " + PRIMARY)
    cases = inputs()
    records, jobs, sources = {}, [], {}
    for folder, groups in batches:
        rows, batch, meta = load_batch(folder, groups, cases)
        require(not records.keys() & rows.keys() and folder.name not in sources, "overlapping batches")
        if folder.parent == CLOUD:
            require((meta["provider"], meta["model"]) == ("dashscope", "deepseek-v4-pro"), "wrong provider")
        sources[folder.name] = meta
        records.update(rows)
        jobs.extend(batch)
    require(len({m["version"] for m in sources.values()}) == 1, "mixed versions")
    payload = dict(jobs=jobs, functions=sorted(_FUNCTIONS))
    secondary = json.loads(subprocess.check_output(
        [str(Path(second_python).resolve()), "-I", "-B", str(Path(__file__).resolve()), "--worker"],
        input=json.dumps(payload).encode(), timeout=300))
    require(secondary["sqlite"] == SECONDARY, "secondary Python must use SQLite " + SECONDARY)
    reviews = {PRIMARY: engine(payload), SECONDARY: secondary}
    attempts = compare_attempts(jobs, cases, reviews)
    for row in records.values():
        annotate(row, attempts)
    groups = {g: summarize([r for r in records.values() if r["group"] == g])
              for g in sorted({r["group"] for r in records.values()})}
    diff = {k: [] for k in ("raw", "ordered", "multiset", "score", "failed", "variant", "truncated", "primary_drift")}
    for key, job in attempts.items():
        change = job["cross_engine"]
        for name, field in (("raw", "raw_equal"), ("ordered", "ordered_equal"), ("multiset", "multiset_equal")):
            if change["original"].get(field) is False:
                diff[name].append(key)
        if change["original"].get("match_changed"):
            diff["score"].append(key)
        if change.get("variant", {}).get("match_changed"):
            diff["variant"].append(key)
        if any(d.get("incomplete") for d in change.values()):
            diff["failed"].append(key)
        if job["truncated"] or any(e["original"].get("truncated") for e in job["engines"].values()):
            diff["truncated"].append(key)
        if job["archived_match"] != (job["engines"][PRIMARY]["original"]["matched"] is True):
            diff["primary_drift"].append(key)
    summary = dict(inputs=sources, controls={k: HASH[k] for k in (DB, DATA)},
                   engines={v: d["python"] for v, d in reviews.items()}, questions=len(records),
                   executed=len(attempts), groups=groups, differences=diff)
    for folder, _ in batches:
        for name, value in sources[folder.name]["sha256"].items():
            require(digest((folder / name).read_bytes()) == value, "input changed during review")
    report = render(summary, attempts)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in (("questions", records), ("attempts", attempts)):
        with (out / (name + ".jsonl")).open("w", encoding="utf8", newline="\n") as f:
            for item in rows.values():
                f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(out / "fixtures.json", {v: d["controls"] for v, d in reviews.items()})
    write_json(out / "summary.json", summary)
    (out / "README.md").write_bytes(report.encode())
    return summary


def main():
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(engine(json.load(sys.stdin.buffer)), allow_nan=False))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--second-python", type=Path, default=SECOND_PYTHON)
    parser.add_argument("--bfs", action="store_true", help="include completed bfs_01 group D")
    args = parser.parse_args()
    batches = [(CLOUD / "core_01", "AEFH")]
    if args.bfs:
        batches.append((CLOUD / "bfs_01", "D"))
    result = review(batches, args.second_python, OUT)
    for g, data in result["groups"].items():
        print(g, {k: len(data["final"][k]) for k in ("matched", "disproved", "untested", "survived")})
    print("executed", result["executed"], "output", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
