"""Offline reconciliation of P1 DashScope evidence. No SDK, model or credentials."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "evidence/dashscope"
OUTPUT = ROOT / "evidence/cloud_review/billing"
VERSION = "b7efee3e4b0ec2e128e098000713bbbfee54355323ce7258e7e06429c3ab90c8"
MODEL = "deepseek-v4-pro"
URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
PRICES = dict(input=12, cached_input=1, output=24)  # micro-yuan per token
LIMITS = dict(calls=650, tokens=1_660_000, micro_cny=20_000_000, pilot_micro_cny=1_000_000)
PROJECTIONS = {
    "dev": "9636394b85b0f396a85a1013df596807e2e32899728ede52ccb8c630df81e98e",
    "test": "2575342df5f76e08c388bd7cec6a235537138422834563f3656f18aca25fcac1",
}
STAGES = {"pilot": ("dev", "A", 2), "roles": ("dev", "EFH", 1),
          "core": ("test", "AEFH", 60), "bfs": ("test", "D", 60)}
# Pin the independently reviewed checkpoint even if interruption.json is edited
# together with the evidence. Keep this audit independent of the launch script.
INTERRUPTED_PREFIXES = {
    "raw": (507802, "b7a182b44f910011e32a4997854be454aa11450201f49260595279f81738fa1f"),
    "dispatch": (40050, "7e086a3466476febf3bcef89f41ae9b92f5f8a4b8a5f234bc8282ff6d02952ad"),
    "ledger": (192316, "a818c5a1bd9fdd51ee0f00a46852743d801bde5159ddac8263069308e5498829"),
}
INTERRUPTED_AFTER = 185
INTERRUPTED_KEY = ["T047", "H"]


def check(valid, message):
    if not valid:
        raise ValueError(message)


def utc(text):
    t = datetime.fromisoformat(text)
    check(t.utcoffset() == timedelta(), "expected a UTC time")
    return t


def full_price(i, o):
    return i * PRICES["input"] + o * PRICES["output"]


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def replay(events):
    """Check every reserve/settlement, including the high-water mark before each API call."""
    charges = {}
    used = Counter({k: 0 for k in LIMITS})
    high = used.copy()
    previous = None
    for e in events:
        n = e["n"]
        t = utc(e["utc"])
        check(previous is None or previous <= t, f"ledger time #{n}")
        previous = t
        if e["event"] == "reserve":
            check(type(n) is int and n == len(charges) + 1, f"ledger sequence #{n}")
            used["calls"] += 1
            i, o = e["input_bound"], e["output_bound"]
            charges[n] = (e, None)
        else:
            check(e["event"] == "settle" and type(n) is int and n in charges and n == len(charges),
                  f"settle sequence #{n}")
            before, settled = charges[n]
            check(not settled and all(e[k] == before[k] for k in
                  ("batch", "pilot", "key", "role", "input_bound", "output_bound")), f"settle #{n}")
            i, o = e["input"], e["output"]
            check(i <= before["input_bound"] and o <= before["output_bound"], f"usage bound #{n}")
            used["tokens"] -= before["tokens"]
            used["micro_cny"] -= before["micro_cny"]
            if e["pilot"]:
                used["pilot_micro_cny"] -= before["micro_cny"]
            charges[n] = (before, e)
        check(type(i) is int and i > 0 and type(o) is int and o >= 0 and
              e["tokens"] == i + o and e["micro_cny"] == full_price(i, o), f"ledger amount #{n}")
        used["tokens"] += e["tokens"]
        used["micro_cny"] += e["micro_cny"]
        if e["pilot"]:
            used["pilot_micro_cny"] += e["micro_cny"]
        for key, limit in LIMITS.items():
            check(used[key] <= limit, f"budget {key} #{n}")
            high[key] = max(high[key], used[key])
    return charges, dict(used=used, peak=high, limits=LIMITS,
                         remaining={k: v - used[k] for k, v in LIMITS.items()})


def verify_manifest(spec, first):
    split, groups, count = STAGES[spec["stage"]]
    projection = ROOT / "phase2" / (split + ".jsonl")
    digest = sha256(projection.read_bytes()).hexdigest()
    check(digest == PROJECTIONS[split], "question projection changed")
    ids = [q["id"] for q in read_rows(projection)[:count]]
    check((spec["split"], spec["groups"], spec["ids"]) == (split, groups, ids)
          and len(ids) == count, "stage or question order")
    check(0 < spec["max_calls"] <= LIMITS["calls"] and
          (spec["stage"] != "pilot" or spec["max_calls"] == 2), "batch cap")
    sources = spec["sources"]
    # bench.metadata reuses 'path' in its code loop after validating the real projection.
    check(spec["projection"] in (digest, sources["phase2/bailian.py"]), "manifest projection")
    check(sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest() == spec["version"] == VERSION,
          "inference version")
    protocol = dict(provider="dashscope", model=MODEL, temperature=0, fallback=None,
                    target=dict(url=URL, enable_thinking=False, stream=False),
                    SDK_retries=0, H_transport_retries=1, timeout_s=60, rotation="left_by_question",
                    caps=dict(coder=320, planner=512, validator=384, summarizer=256),
                    H=dict(max_calls=12, max_tokens=32000, timeout_s=90), retriever="onnx",
                    switches=dict(ASKDATA_RESULT_CHECKS="0", ASKDATA_TABLE_ANSWER="0",
                                  ASKDATA_QUESTION_PLAN="0"))
    check(all(spec[k] == v for k, v in protocol.items()) and
          all(spec[k] == first[k] for k in ("packages", "python", "db", "sqlite", "frozen")),
          "provider or run protocol")
    check(all(spec["budget"][k] == v for k, v in LIMITS.items()) and
          spec["budget"]["micro_cny_per_token"] == [12, 24], "budget policy")
    expected = []
    for p, qid in enumerate(ids):
        off = p % len(groups)
        expected.extend([qid, g] for g in groups[off:] + groups[:off])
    return expected


def check_dispatch(n, reserve, dispatch, key, batch, spec, number):
    check(type(n) is int and type(dispatch.get("global_number")) is int
          and type(dispatch.get("number")) is int
          and dispatch == dict(global_number=n, number=number, utc=reserve["utc"], key=key)
          and reserve["batch"] == batch and reserve["key"] == key
          and reserve["pilot"] is (spec["stage"] == "pilot")
          and reserve["role"] in spec["caps"], f"dispatch #{n}")


def check_call(call, reserve, settle, dispatch, key, record, batch, spec, number):
    n = call["global_number"]
    check_dispatch(n, reserve, dispatch, key, batch, spec, number)
    check(reserve["role"] == call["role"], f"dispatch role #{n}")
    check(utc(record["start"]) <= utc(reserve["utc"]) <=
          utc((settle or reserve)["utc"]) <= utc(record["end"]), f"call time #{n}")
    check(0 < call["limit"] == reserve["output_bound"] <= spec["caps"][call["role"]]
          and reserve["input_bound"] == call["prompt_bytes"] + 1024
          and re.fullmatch("[0-9a-f]{64}", call["prompt_sha"])
          and 0 <= call["timeout_s"] <= spec["timeout_s"]
          and 0 <= call["ms"] <= record["ms"] + 0.01, f"request limits #{n}")
    i, o, cache = call["input_tokens"], call["output_tokens"], call.get("cached_tokens")
    estimate = None
    if settle:
        check((i, o, call["micro_cny"]) == (settle["input"], settle["output"], settle["micro_cny"]),
              f"usage #{n}")
        if cache is not None:
            check(type(cache) is int and 0 <= cache <= i, f"cache #{n}")
            estimate = full_price(i - cache, o) + PRICES["cached_input"] * cache
    else:
        check(call.get("micro_cny") is None and call["reserved_micro_cny"] == reserve["micro_cny"]
              and not (type(i) is int and i > 0 and type(o) is int and o >= 0), f"pending #{n}")
    return call_row(call, reserve, settle, spec["version"], estimate)


def call_row(call, reserve, settle, version, estimate):
    interrupted = call is None
    if interrupted:
        # Only wallet facts survived. Even settled calls have no cached counts or latency.
        call = dict(global_number=reserve["n"], role=reserve["role"], limit=reserve["output_bound"],
                    input_tokens=settle["input"] if settle else None,
                    output_tokens=settle["output"] if settle else None)
    fields = ("role", "global_number", "model", "fingerprint", "request_id", "http_status", "finish",
              "error", "error_code", "prompt_sha", "input_tokens", "output_tokens", "cached_tokens",
              "reasoning_tokens", "ms", "limit", "timeout_s")
    row = {k: call.get(k) for k in fields}
    ok = None if interrupted else (row["model"] == MODEL and row["finish"] == "stop" and row["http_status"] == 200
          and row["reasoning_tokens"] in (None, 0) and bool(row["request_id"])
          and bool(call.get("content")) and not row["error"])
    return dict(row, batch=reserve["batch"], id=reserve["key"][0], group=reserve["key"][1],
                version=version, interrupted=interrupted,
                reserved_utc=reserve["utc"], settled_utc=settle["utc"] if settle else None,
                usage_known=bool(settle), response_ok=ok, budget_tokens=(settle or reserve)["tokens"],
                budget_micro_cny=(settle or reserve)["micro_cny"], estimated_micro_cny=estimate,
                billed_micro_cny=None)


def interrupted_calls(folder, spec, records, dispatched, charges):
    """Allow only the documented gap between the original records and their continuation."""
    marker = folder / "interruption.json"
    if not marker.exists():
        return []
    checkpoint = json.loads(marker.read_text(encoding="utf8"))
    if folder.name == "bfs_01":
        key = ["T040", "D"]
        check(spec["stage"]=="bfs" and spec["max_calls"]==60 and checkpoint["original_batch_cap"]==60
              and checkpoint["recovery_batch_cap"]==61 and checkpoint["completed_before"]==39
              and checkpoint["lost_key"]==key and checkpoint["orphan_dispatches"]==dispatched[39:40],
              "BFS interruption")
        for stem, size, expected in (
                ("raw",58084,"b3e49c1f980e2f1ed229fe309a6972a02eac96f907ef921cc496f82aab99ed88"),
                ("dispatch",4111,"efffe4aeb26d3e1cab6e811272a726324320ee8a6633cf558f0a9c36357578c5"),
                ("ledger",265678,"39ceeec67c33091935eda1fffc2f491f525cf349fbb165d21a397d7ddf5ee291")):
            buf=((folder.parent if stem=="ledger" else folder)/(stem+".jsonl")).read_bytes()[:size]
            check(checkpoint[stem+"_bytes"]==size and sha256(buf).hexdigest()==checkpoint[stem+"_sha256"]
                  ==expected, "BFS prefix "+stem)
        reserve,settle=charges[548]
        check_dispatch(548,reserve,dispatched[39],key,folder.name,spec,40)
        check(settle is None and reserve["role"]=="coder" and reserve["output_bound"]==320,"BFS #548")
        return [call_row(None,reserve,None,spec["version"],None)]
    check(folder.name == "core_01" and spec["stage"] == "core"
          and checkpoint.get("lost_key") == INTERRUPTED_KEY
          and checkpoint.get("completed_before") == INTERRUPTED_AFTER, "unexpected interruption")
    for name, (length, digest) in INTERRUPTED_PREFIXES.items():
        path = (folder.parent if name == "ledger" else folder) / (name + ".jsonl")
        prefix = path.read_bytes()[:length]
        check(checkpoint.get(name + "_bytes") == length and checkpoint.get(name + "_sha256") == digest
              and len(prefix) == length and sha256(prefix).hexdigest() == digest,
              f"interruption {name} prefix")
    start = sum(len(r["calls"]) for r in records[:INTERRUPTED_AFTER])
    lost = dispatched[start:start + 12]
    check(len(records) >= INTERRUPTED_AFTER and start == 375 and len(lost) == 12
          and checkpoint.get("orphan_dispatches") == lost, "interruption dispatches")
    if len(records) > INTERRUPTED_AFTER:
        resumed = records[INTERRUPTED_AFTER]
        check([resumed["id"], resumed["group"]] == INTERRUPTED_KEY and resumed["calls"],
              "missing replacement")
    rows = []
    for n, dispatch in enumerate(lost, 385):
        check(n in charges, f"missing interruption charge #{n}")
        reserve, settle = charges[n]
        check_dispatch(n, reserve, dispatch, INTERRUPTED_KEY, folder.name, spec, start + len(rows) + 1)
        check((settle is None) == (n == 396) and reserve["input_bound"] > 1024
              and 0 < reserve["output_bound"] <= spec["caps"][reserve["role"]],
              f"interruption charge #{n}")
        rows.append(call_row(None, reserve, settle, spec["version"], None))
    return rows


def totals(calls):
    settled = [c for c in calls if c["usage_known"]]
    priced = [c for c in calls if c["estimated_micro_cny"] is not None]
    subtotal = sum(c["estimated_micro_cny"] for c in priced)
    return dict(calls=len(calls), input_tokens=sum(c["input_tokens"] for c in settled),
                output_tokens=sum(c["output_tokens"] for c in settled),
                cached_tokens=sum(c["cached_tokens"] for c in priced) if priced or not calls else None,
                unknown_usage=len(calls) - len(settled), unknown_estimates=len(calls) - len(priced),
                interrupted_calls=sum(c["interrupted"] for c in calls),
                unknown_responses=sum(c["response_ok"] is None for c in calls),
                response_issues=sum(c["response_ok"] is False for c in calls),
                budget_tokens=sum(c["budget_tokens"] for c in calls),
                pending_micro_cny=sum(c["budget_micro_cny"] for c in calls if not c["usage_known"]),
                unpriced_max_micro_cny=sum(c["budget_micro_cny"] for c in calls
                                           if c["estimated_micro_cny"] is None),
                budget_micro_cny=sum(c["budget_micro_cny"] for c in calls),
                known_subtotal_micro_cny=subtotal,
                estimated_micro_cny=subtotal if len(priced) == len(calls) else None,
                billed_micro_cny=None)


def percentiles(rows):
    latencies = sorted(r["ms"] for r in rows)
    return {f"p{p}": latencies[ceil(p * len(rows) / 100) - 1] if rows else None for p in (50, 95, 99)}


def audit(source=SOURCE):
    check(not (source / "active.lock").exists(), "active run, wait for the lock to clear")
    ledger = source / "ledger.jsonl"
    ledger_hash = sha256(ledger.read_bytes()).hexdigest()
    charges, budget = replay(read_rows(ledger))
    specs = {p.parent.name: json.loads(p.read_text(encoding="utf8")) for p in source.glob("*/run.json")}
    order = sorted(specs, key=lambda name: utc(specs[name]["started_utc"]))
    check([specs[name]["stage"] for name in order] == list(STAGES)[:len(order)] and order, "batch order")
    first = specs[order[0]]
    calls, questions, batches, arms, interruptions = [], [], {}, {}, {}
    for batch in order:
        folder, spec = source / batch, specs[batch]
        expected = verify_manifest(spec, first)
        records = read_rows(folder / "raw.jsonl")
        dispatched = read_rows(folder / "dispatch.jsonl")
        check([[r["id"], r["group"]] for r in records] == expected[:len(records)], f"rotation {batch}")
        if batch != order[-1]:
            check(len(records) == len(expected), f"incomplete prerequisite {batch}")
            if spec["split"] == "dev":
                check(all(r["success"] for r in records), f"failed prerequisite {batch}")
        lost = interrupted_calls(folder, spec, records, dispatched, charges)
        bfs_resume = bool(lost and batch=="bfs_01")
        check(len(dispatched) == sum(len(r["calls"]) for r in records) + len(lost) <= spec["max_calls"]+int(bfs_resume),
              f"interrupted dispatch or cap in {batch}")
        if spec["split"] == "test":
            check(spec["pilot"] == order[1], "wrong role pilot")
        previous = utc(spec["started_utc"])
        offset = 0
        for index, r in enumerate(records, 1):
            key = [r["id"], r["group"]]
            check(r["version"] == spec["version"], f"version {batch} {key}")
            check(previous <= utc(r["start"]) <= utc(r["end"]) and isfinite(r["ms"])
                  and r["ms"] >= 0, f"record time {batch} {key}")
            previous = utc(r["end"])
            current = []
            for c in r["calls"]:
                n = len(calls) + 1
                check(n in charges and c["global_number"] == n, f"call sequence #{n}")
                row = check_call(c, *charges[n], dispatched[offset], key, r, batch, spec, offset + 1)
                offset += 1
                calls.append(row)
                current.append(row)
            metrics = r.get("metrics", {})
            retries = metrics.get("retries", 0 if key[1] != "H" else None)
            check(not metrics.get("fallbacks") and (key[1] == "H" or not retries), "retry protocol")
            if key[1] == "H":
                check(len(current) <= spec["H"]["max_calls"], "H cap")
                if metrics:
                    # RunContext reserves before Wallet. A blocked retry can increment only the former.
                    gap = metrics["calls"] - len(current)
                    check(gap >= 0 and (not gap or not r["success"])
                          and 0 <= retries <= sum(bool(c["error"]) for c in current) + gap,
                          "H retries")
                    if not gap and all(c["usage_known"] for c in current):
                        check(metrics["tokens"] == sum(c["budget_tokens"] for c in current)
                              and metrics["calls_by_role"] == Counter(c["role"] for c in current),
                              "H usage")
            questions.append(dict(totals(current), batch=batch, id=key[0], group=key[1],
                version=r["version"], start=r["start"], end=r["end"], ms=r["ms"], success=r["success"],
                exit=r["exit"], global_numbers=[c["global_number"] for c in current],
                runtime_retries=retries, sql_attempts=len(r["attempts"]), repair_rounds=r.get("rounds_used")))
            if lost and index == (39 if bfs_resume else INTERRUPTED_AFTER):
                check(previous <= utc(lost[0]["reserved_utc"]) and len(calls) + 1 == lost[0]["global_number"],
                      "interruption sequence")
                calls.extend(lost)
                offset += len(lost)
                previous = utc(lost[-1]["reserved_utc"])
                interruptions[f"{batch}/{lost[0]['group']}"] = dict(totals(lost), id=lost[0]["id"], group=lost[0]["group"], batch=batch,
                    global_numbers=[c["global_number"] for c in lost], latency_ms=None, model_latency_ms=None)
        batches[batch] = dict(stage=spec["stage"], split=spec["split"], planned=len(expected),
            recorded=len(records), started_utc=spec["started_utc"], last_utc=records[-1]["end"] if records else None,
            manifest_projection=spec["projection"], checked_projection=PROJECTIONS[spec["split"]],
            complete=len(records) == len(expected))
        for group in spec["groups"]:
            q = [r for r in questions if r["batch"] == batch and r["group"] == group]
            c = [r for r in calls if r["batch"] == batch and r["group"] == group and not r["interrupted"]]
            arms[f"{batch}/{group}"] = dict(totals(c), questions=len(q), failed=sum(not x["success"] for x in q),
                latency_ms=percentiles(q), model_latency_ms=percentiles(c),
                retries=sum(x["runtime_retries"] or 0 for x in q),
                unknown_retries=sum(x["runtime_retries"] is None for x in q))
    ids = [r["request_id"] for r in calls if r["request_id"]]
    check(len(set(ids)) == len(ids), "duplicate request id")
    combined = totals(calls)
    check(len(calls) == len(charges) and combined["budget_micro_cny"] == budget["used"]["micro_cny"]
          and combined["budget_tokens"] == budget["used"]["tokens"], "unmatched ledger")
    check(not (source / "active.lock").exists() and sha256(ledger.read_bytes()).hexdigest() == ledger_hash,
          "ledger changed during audit")
    report = dict(version=VERSION, ledger_sha256=ledger_hash, prices=PRICES, budget=budget,
        batches=batches, arms=arms, interruptions=interruptions, totals=combined,
        model=MODEL, url=URL, sqlite=first["sqlite"],
        fingerprints=sorted({r["fingerprint"] for r in calls if r["fingerprint"]}),
        missing_fingerprints=sum(r["fingerprint"] is None for r in calls),
        missing_reasoning=sum(r["reasoning_tokens"] is None for r in calls),
        role_calls=Counter(r["role"] for r in calls),
        failures=[(r["batch"], r["id"], r["group"], r["exit"]) for r in questions if not r["success"]],
        unknown_responses=[r["global_number"] for r in calls if r["response_ok"] is None],
        response_issues=[r["global_number"] for r in calls if r["response_ok"] is False])
    return report, questions, calls


def yuan(value):
    return "未知" if value is None else f"{value / 1_000_000:.6f}"


def beijing(text):
    return utc(text).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S") if text else "无"


def markdown(report):
    t = report["totals"]
    b = report["budget"]
    used, rest = b["used"], b["remaining"]
    estimate = ("按缓存估算的总额**未知**" if t["estimated_micro_cny"] is None
                else f"按缓存估算合计 **{yuan(t['estimated_micro_cny'])} 元**")
    cached = f"{t['cached_tokens']:,}" if t["cached_tokens"] is not None else "未知"
    lines = [
        "# 百炼云端实验对账",
        "",
        f"共派发 **{used['calls']} / 650 次**，含开发预试、失败、已派发重试及中断请求。{estimate}，"
        f"按全价及未结预留占用 **{yuan(used['micro_cny'])} / 20 元**。"
        f"剩余预算 {yuan(rest['micro_cny'])} 元、{rest['calls']} 次及 {rest['tokens']:,} Token。",
        "",
        f"用量已回传的请求共输入 {t['input_tokens']:,} Token，已知缓存命中 {cached}，"
        f"输出 {t['output_tokens']:,}。明细齐全的请求按缓存估算小计 **{yuan(t['known_subtotal_micro_cny'])} 元**。"
        f"另有 {t['unknown_estimates']} 次缺用量或缓存明细，按全价和预留计算的上限为 "
        f"**{yuan(t['unpriced_max_micro_cny'])} 元**，其中 {t['unknown_usage']} 次用量未结，"
        f"保留 {yuan(t['pending_micro_cny'])} 元。",
        "",
        "按[北京区模型单价](https://help.aliyun.com/zh/model-studio/deepseek-v4-pro)逐次计算。"
        "每百万 Token 的未命中输入 12 元、缓存命中输入 1 元、输出 24 元。命中数已计入输入。"
        "预试抵扣由账户所有人确认正常，实验文件未含服务商账单，实际金额、抵扣和现金实付未知。"
        "请按请求 ID 和时段核对云端费用明细。所有 JSON 金额单位为微元，未知金额记 null。",
        "",
        "## 分批复查",
        "",
        "|批次|用途|北京开始时间|北京结束时间|已记录 / 计划题组|",
        "|---|---|---|---|---:|",
    ]
    for batch, row in report["batches"].items():
        lines.append(f"|[{batch}](../../dashscope/{batch}/run.json)|{row['split']}|"
                     f"{beijing(row['started_utc'])}|{beijing(row['last_utc'])}|"
                     f"{row['recorded']} / {row['planned']}|")
    lines.extend([
        "",
        "|批次与组别|题数|流程失败|派发|重试|输入|命中|输出|估价（元）|预算（元）|流程 P50 / P95 秒|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, row in report["arms"].items():
        latency = " / ".join(f"{ms / 1000:.3f}" if ms is not None else "—"
                             for ms in (row["latency_ms"]["p50"], row["latency_ms"]["p95"]))
        retries = str(row["retries"]) + (f"（{row['unknown_retries']} 题未知）" if row["unknown_retries"] else "")
        lines.append(f"|{key}|{row['questions']}|{row['failed']}|{row['calls']}|{retries}|"
                     f"{row['input_tokens']}|{row['cached_tokens'] if row['cached_tokens'] is not None else '未知'}|"
                     f"{row['output_tokens']}|"
                     f"{yuan(row['estimated_micro_cny'])}|{yuan(row['budget_micro_cny'])}|{latency}|")
    for key, row in report["interruptions"].items():
        numbers = row["global_numbers"]
        lines.extend(["", f"**{key} 中断开销**　[{row['id']} 首次运行](../../dashscope/{row['batch']}/interruption.json)"
                      f"派发 {row['calls']} 次（全局编号 {numbers[0]}–{numbers[-1]}）。"
                      f"已结算 {row['calls'] - row['unknown_usage']} 次，共输入 {row['input_tokens']:,}、"
                      f"输出 {row['output_tokens']:,} Token。第 {numbers[-1]} 次用量未知，"
                      f"全额保留 {yuan(row['pending_micro_cny'])} 元。中断开销上限 "
                      f"{yuan(row['unpriced_max_micro_cny'])} 元已计入总预算。缓存、延迟和响应状态未知。"
                      "上表只统计已写入完整题目记录的请求，中断开销单列，续跑记录按同题计一次。"])
    lines.extend([
        "",
        "按批次分别统计。流程失败依据 raw.success，SQL 结果正确性另行评分。延迟含失败，按最近秩取分位数。"
        "重试取 H 的运行时计数，可能包括提交前受预算阻止的重试。多轮 SQL 修正独立计数。"
        "实际派发以全局编号为准。D 原批次计划 60 次。第 548 次中断后，恢复脚本另给 1 次补齐未落盘的题，"
        "故 D 实际派发 61 次。前后共用同一总预算。",
        "",
        "## 复核依据与局限",
        "",
        f"- 已核对全局编号、分批派发、题组轮转、用量及每次预留和结转后的限额。"
        f"最高占用 {yuan(b['peak']['micro_cny'])} 元和 {b['peak']['tokens']:,} Token，"
        f"开发两题预试最高占用 {yuan(b['peak']['pilot_micro_cny'])} / 1 元。",
        f"- 配置为 {URL}，模型别名 {MODEL}，温度 0、非流式、enable_thinking=false。"
        "SDK 重试 0，仅 H 允许一次传输重试，无备用供应商。此处核对批次配置和响应记录。",
        f"- 已知响应异常 {t['response_issues']} 次，响应状态未知 {t['unknown_responses']} 次，"
        f"模型指纹缺失 {report['missing_fingerprints']} 次，推理 Token 明细缺失 {report['missing_reasoning']} 次。"
        "别名不能确认底层权重版本，缺失字段不作零值推断。",
        f"- 实验版本 {VERSION}，SQLite {report['sqlite']}。校验了 run.json 源码摘要清单、"
        "逐题版本号、题集文件哈希和题号顺序。原 phase2/bench.py 的 metadata 在校验题集后重用 path，"
        "使 run.json 中的 projection 误记为 phase2/bailian.py 的摘要。保留原件，"
        "summary.json 分列 manifest_projection 与 checked_projection。",
        "",
        "[逐题费用与失败原因](questions.jsonl) · [逐次请求、用量与时间](calls.jsonl) · "
        "[汇总及异常编号](summary.json) · [原始共享账本](../../dashscope/ledger.jsonl)",
    ])
    return "\n".join(lines) + "\n"


def write(source=SOURCE, out=OUTPUT):
    check(not out.resolve().is_relative_to(source.resolve()), "cannot write inside original evidence")
    report, questions, calls = audit(source)
    out.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("questions.jsonl", questions), ("calls.jsonl", calls)):
        (out / filename).write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False)
                                            + "\n" for r in rows), encoding="utf8")
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (out / "README.md").write_text(markdown(report), encoding="utf8")
    return report


if __name__ == "__main__":
    print(json.dumps(write()["totals"], indent=2))
