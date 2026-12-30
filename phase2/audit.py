"""Offline audit of the frozen phase-one benchmark. Python 3.10+, stdlib only.

Run from the project root with python -B phase2/audit.py. Only audit.json and
历史审计.md next to this script are updated. No model, application or .env import.
"""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from math import ceil, comb
from pathlib import Path
import re
import sqlite3
from statistics import mean
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "evaluation/results"
DB = ROOT / "data/chinook.db"
MANIFEST_HASH = "f97e2b80cf4243a7b22d8ec9835d9dfd8e6cea0c415cc420835182dcd6e617d9"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, lines=False):
    data = path.read_text(encoding="utf-8-sig")
    return [json.loads(line) for line in data.splitlines()] if lines else json.loads(data)


def report(name):
    return read(RESULTS / (name + ".json"))


def records(name, cases):
    rows = read(RESULTS / (name + ".jsonl"), lines=True)
    require([r["id"] for r in rows] == list(cases), f"{name}: missing, duplicate or reordered IDs")
    return rows


def verify_files():
    # The manifest is a post-run inventory, not an attestation of runtime code.
    require(sha256((RESULTS / "manifest.json").read_bytes()).hexdigest() == MANIFEST_HASH,
            "Phase-one manifest changed. Use the original snapshot.")
    m = report("manifest")
    require(sha256(DB.read_bytes()).hexdigest() == m["database_sha256"], "Database changed")
    sources = m["source_sha256"]
    results = {"evaluation/results/" + p: s for p, s in m["results_sha256"].items()}
    upstream = {"upstream/" + p: s for p, s in m["original_backend_sha256"].items()}

    def changed(files):
        return [p for p, h in files.items()
                if not (ROOT / p).is_file() or sha256((ROOT / p).read_bytes()).hexdigest() != h]

    drift = changed(sources)
    invalid = changed(results) + [p for p in drift if p.startswith("evaluation/data/")]
    require(not invalid, f"Phase-one evidence changed or missing: {invalid}")
    archive = HERE / "snapshots/phase1.zip"
    verified = 0
    if archive.is_file():
        with ZipFile(archive) as frozen:
            for path, digest in {**sources, **results, **upstream}.items():
                require(sha256(frozen.read(path)).hexdigest() == digest, f"Snapshot mismatch: {path}")
                verified += 1
    return dict(manifest_sha256=MANIFEST_HASH, db_sha256=m["database_sha256"],
                cases_sha256=sources["evaluation/data/cases.jsonl"], archived_verified=verified,
                sources=len(sources), results=len(results), upstream=len(upstream), source_drift=drift,
                recorded_models=m["ollama_model_sha256"], sqlite=sqlite3.sqlite_version)


def connect(reverse):
    db = sqlite3.connect(DB.as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("PRAGMA reverse_unordered_selects=" + ("ON" if reverse else "OFF"))
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}

    def authorize(action, arg1, arg2, source, trigger):
        if action in allowed and (arg2 or "").lower() != "load_extension":
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    db.set_authorizer(authorize)
    return db


def matches(case, rows):
    # Mirror evaluation/common.py for these (nonempty, <=5-row) golden answers.
    def rounded(values):
        return [tuple(round(x, 6) if isinstance(x, float) else x for x in row) for row in values]

    got, expected = rounded(rows), rounded(case["expected"])
    return got == expected if case["ordered"] else Counter(got) == Counter(expected)


def dataset(db, reverse):
    rows = read(ROOT / "evaluation/data/cases.jsonl", lines=True)
    dev = [r for r in rows if r["split"] == "dev"]
    test = {r["id"]: r for r in rows if r["split"] == "test"}
    require(len(dev) == 24 and len(test) == 60 and len(rows) == 84, "Unexpected split")
    for r in rows:
        for connection in (db, reverse):
            require([list(x) for x in connection.execute(r["sql"])] == r["expected"], r["id"])
    overlap = {}
    for key in ("tables", "columns"):
        overlap[key] = {t["id"]: [d["id"] for d in dev if set(t[key]) == set(d[key])]
                        for t in test.values() if any(set(t[key]) == set(d[key]) for d in dev)}
    shapes = {re.sub(r"'[^']*'|\b\d+(?:\.\d+)?\b", "?", r["sql"].lower()) for r in rows}
    answers = {json.dumps(d["expected"]) for d in dev}
    info = dict(dev=len(dev), test=len(test), gold_verified_both=len(rows),
                unique_questions=len({r["question"].casefold() for r in rows}), unique_shapes=len(shapes),
                unique_sql=len({r["sql"] for r in rows}), structural_overlap=overlap,
                same_answer=[t["id"] for t in test.values() if json.dumps(t["expected"]) in answers],
                result_rows=Counter(len(r["expected"]) for r in rows),
                ambiguous=len(read(ROOT / "evaluation/data/ambiguous.jsonl", lines=True)),
                historical_independent_checks=report("dataset")["independently_recomputed"])
    return test, info


def paired(before, after):
    gains = [uid for uid in before if after[uid] and not before[uid]]
    losses = [uid for uid in before if before[uid] and not after[uid]]
    n = len(gains) + len(losses)
    tail = sum(comb(n, k) for k in range(min(len(gains), len(losses)) + 1))
    return dict(gains=gains, losses=losses, p_exact=min(1., 2 * tail / 2**n))


def chance(remaining, missing, draws):
    return comb(remaining - missing, draws - missing) / comb(remaining, draws) if draws >= missing else 0.


def retrieval(cases, generation, n_tables):
    log = report("retrieval_test_details")
    summary = {}
    full = {}
    overall = report("retrieval_test")["all"]
    for name, rows in log.items():
        require([r["id"] for r in rows] == list(cases), name)
        row = {key: round(mean(r[key] for r in rows), 6)
               for key in ("table_precision", "table_recall", "column_recall", "schema_bytes", "k")}
        row["all_tables"] = [sum(r["all_tables"] for r in rows), len(rows)]
        edges = [r["all_edges"] for r in rows if r["all_edges"] is not None]
        row["all_edges"] = [sum(edges), len(edges)]
        require(row.items() <= overall[name].items(), name)
        if name in ("base", "base_bfs", "wider_bfs", "rewrite_bfs"):
            # The details log stores unrounded per-query precision, not table names.
            sizes = []
            for r in rows:
                hits = len(cases[r["id"]]["tables"]) - len(r["missing"])
                require(hits and r["table_precision"], f"Cannot infer table count: {r['id']}")
                size = hits / r["table_precision"]
                require(abs(round(size) - size) < 1e-8, r["id"])
                sizes.append(round(size))
            full[name] = sizes.count(n_tables)
        row["multihop"] = sum(r["all_tables"] for r in rows if len(cases[r["id"]]["tables"]) >= 3)
        row["added"] = sum(len(r["added"]) for r in rows)
        summary[name] = row
    pairs = {}
    for a, b in (("rrf", "base"), ("base", "base_bfs"), ("base", "old_retry"),
                 ("old_retry", "wider"), ("wider", "wider2"), ("wider2", "rewrite")):
        delta = paired(*({r["id"]: r["all_tables"] for r in log[k]} for k in (a, b)))
        delta.update(same_order=sum(x["fields"] == y["fields"] for x, y in zip(log[a], log[b])),
                     same_set=sum(set(x["fields"]) == set(y["fields"]) for x, y in zip(log[a], log[b])))
        pairs[a + "_to_" + b] = delta

    probabilities = {}
    for g, base, bfs in zip(generation, log["base"], log["base_bfs"]):
        uid = g["id"]
        seeds = set(g["base"]["tables"])
        extra = set(g["bfs"]["bridge"])
        needed = set(cases[uid]["tables"])
        require(not seeds & extra and seeds | extra == set(g["bfs"]["tables"]), uid)
        require(needed - seeds == set(base["missing"]) and needed - (seeds | extra) == set(bfs["missing"]), uid)
        remaining, missing, draws = n_tables - len(seeds), len(needed - seeds), len(extra)
        probabilities[uid] = dict(remaining=remaining, missing=missing, draws=draws,
                                  expected=chance(remaining, missing, draws), full_db=remaining == draws)
    fixed = report("controls_test_details")
    fixed_count = sum(chance(r["remaining"], r["missing"], r["draws"]) for r in fixed)
    require(round(fixed_count, 6) == report("controls_test")["all"]["random_expected_all_tables"], "controls")
    require(full["base_bfs"] == sum(p["full_db"] for p in probabilities.values()), "full DB")
    return dict(strategies=summary, pairs=pairs, dynamic=probabilities, fixed_k8_random=fixed_count,
                dynamic_random=sum(p["expected"] for p in probabilities.values()),
                dynamic_random_multihop=sum(p["expected"] for uid, p in probabilities.items()
                                            if len(cases[uid]["tables"]) >= 3),
                full_database=full)


def replay(db, reverse, cases, rows, agent=False):
    flags, missing_order, flipped, truncated = {}, [], {}, []
    for r in rows:
        uid = r["id"]
        if not r["accepted" if agent else "executed"]:
            require(not r["correct"], uid)
            continue
        sql, case = r["sql"], cases[uid]
        # Gold has <=5 rows, so a 101st row already rules out a match.
        actual = db.execute(sql).fetchmany(101)
        if len(actual) > 100:
            truncated.append(uid)
        flags[uid] = matches(case, actual)
        require(r["correct"] == flags[uid], f"Snapshot replay differs: {uid}")
        if flags[uid] and case["ordered"]:
            if not re.search(r"\border\s+by\b", sql, re.I):
                missing_order.append(uid)
            other = reverse.execute(sql).fetchmany(101)
            if not matches(case, other):
                flipped[uid] = dict(standard=actual, reversed=other)
    return dict(checked=len(flags), matching=[uid for uid, ok in flags.items() if ok],
                exceeds_100=truncated, no_order_keyword=missing_order, reversed_mismatch=flipped)


def p95(values):
    return sorted(values)[ceil(.95 * len(values)) - 1]


def model(db, reverse, cases, tag, suffix, account):
    direct_name, agent_name = "generation_test" + suffix, "agent_test" + suffix
    g, a = records(direct_name, cases), records(agent_name, cases)
    gs, ag = report(direct_name), report(agent_name)
    require(gs["model"] == ag["model"] == account and all(x["digest"] == account for x in a), tag)
    log = report("retrieval_test_details")
    for r, base, bfs in zip(g, log["base"], log["base_bfs"]):
        require(r["seeds"] == base["fields"] and r["bfs"]["bridge"] == bfs["added"], r["id"])
    variants = {}
    for arm in ("base", "bfs"):
        rows = [r[arm] for r in g]
        checked = replay(db, reverse, cases, rows)
        summary = dict(n=len(g), executed=checked["checked"], correct=len(checked["matching"]),
                       errors=dict(Counter(r["code"] for r in rows if r["code"])),
                       mean_tokens=round(mean(r["input_tokens"] + r["output_tokens"] for r in rows), 2),
                       p95_ms=p95([r["ms"] for r in rows]))
        require(summary == gs["all"][arm], (tag, arm))
        variants[arm] = dict(**summary, replay=checked)
    same = [r for r in g if r["base"]["tables"] == r["bfs"]["tables"]]
    variants["same_tables"] = len(same)
    variants["sql_diff_same_tables"] = [r["id"] for r in same if r["base"]["sql"] != r["bfs"]["sql"]]
    variants["paired"] = paired(*({r["id"]: r[k]["correct"] for r in g} for k in ("base", "bfs")))
    checked = replay(db, reverse, cases, a, agent=True)
    retried, callbacks = [r for r in a if r["retry_sql"]], [r for r in a if r["callbacks"]]
    attempts = Counter(x for r in a for step in r["trace"] if step["stage"] == "sql"
                       for x in step.get("outcomes", []))
    for r in a:
        require(r["retry_sql"] == (r["metrics"]["sql_generations"] > 1), r["id"])
        require(r["executed"] == any("executed" in s.get("outcomes", []) for s in r["trace"]), r["id"])
    summary = dict(n=len(a), any_executed=sum(r["executed"] for r in a), accepted=checked["checked"],
                   accepted_truncated=sum(r["truncated"] and r["accepted"] for r in a),
                   correct=len(checked["matching"]), exits=dict(Counter(r["exit"] for r in a)),
                   accepted_not_matching=sum(r["accepted"] and not r["correct"] for r in a),
                   repaired_correct_of_retried=[sum(r["correct"] for r in retried), len(retried)],
                   calls=sum(r["metrics"]["calls"] for r in a),
                   mean_calls=round(mean(r["metrics"]["calls"] for r in a), 3),
                   mean_tokens=round(mean(r["metrics"]["tokens"] for r in a), 2),
                   estimated_tokens=sum(r["metrics"]["estimated_tokens"] for r in a),
                   p95_seconds=p95([r["metrics"]["elapsed_s"] for r in a]))
    require(summary == ag["all"], tag)
    return dict(direct=variants, agent=dict(
        **summary, replay=checked, attempts=attempts,
        executed_without_sql=[r["id"] for r in a if r["executed"] and not r["sql"]],
        callback_types=Counter(x for r in a for x in r["callbacks"]),
        callback_ids=[r["id"] for r in callbacks],
        callback_accepted=[r["id"] for r in callbacks if r["accepted"]],
        callback_matched=[r["id"] for r in callbacks if r["correct"]],
        retried_matched=[r["id"] for r in retried if r["correct"]]))


def historical_totals(name):
    totals = {}
    for variant, group in report(name)["variants"].items():
        summed = {key: sum(row.get(key, 1 if key == "requests" else 0)
                           for row in group["scenarios"].values()) for key in group["total"]}
        require(summed == group["total"], (name, variant))
        totals[variant] = summed
    return totals


def audit():
    identity = verify_files()
    with closing(connect(False)) as db, closing(connect(True)) as reverse:
        cases, data = dataset(db, reverse)
        tables = db.execute("SELECT count(*) FROM sqlite_master WHERE type='table' "
                            "AND name NOT LIKE 'sqlite_%'").fetchone()[0]
        gt = records("generation_test_llama3", cases)
        retrievals = retrieval(cases, gt, tables)
        models = {tag: model(db, reverse, cases, tag, suffix, identity["recorded_models"][tag])
                  for tag, suffix in (("llama3:8b", "_llama3"), ("gemma3:1b", ""))}
    gain_ids = retrievals["pairs"]["base_to_base_bfs"]["gains"]
    gain_rows = {uid: {key: uid in models["llama3:8b"]["direct"][key]["replay"]["matching"]
                       for key in ("base", "bfs")} for uid in gain_ids}
    for uid, row in gain_rows.items():
        row["agent"] = uid in models["llama3:8b"]["agent"]["replay"]["matching"]
        row["full_db"] = retrievals["dynamic"][uid]["full_db"]
    previous = report("audit_matches")
    for name, group in previous["summary"].items():
        disproved = sorted({v["id"] for v in previous["details"]
                            if v["variant"] == name and not v["still_matches"]})
        require(disproved == group["disproved"], name)
    return dict(scope="Offline phase-one replay only. No fresh model, fault, load or policy runs.",
                identity=identity, dataset=data, retrieval=retrievals, model_results=models,
                llama3_new_coverage=gain_rows, historical_counterexamples=previous["summary"],
                historical_repair=historical_totals("repair_checks"), historical_faults=historical_totals("faults"),
                historical_policy=report("sql_checks")["variants"], historical_load=report("load"))


def markdown(out):
    identity, data = out["identity"], out["dataset"]
    stats, models = out["retrieval"], out["model_results"]
    strategies, full = stats["strategies"], stats["full_database"]
    base, bfs = strategies["base"], strategies["base_bfs"]
    pairs, gain = stats["pairs"], out["llama3_new_coverage"]
    direct, agent = models["llama3:8b"]["direct"], models["llama3:8b"]["agent"]
    flip = direct["base"]["replay"]["reversed_mismatch"].get("T013")
    order_result = ("T013 原图预测的编号从 " + str([r[0] for r in flip["standard"]]) +
                    " 变为 " + str([r[0] for r in flip["reversed"]]) + "。") if flip else "本次未复现 T013 顺序变化。"
    coverage = "\n".join(
        f"| {name} | {r['all_tables'][0]} | {r['multihop']} | {r['all_edges'][0]} | "
        f"{r['table_precision']:.2%} | {r['column_recall']:.2%} | {r['schema_bytes']:.0f} |"
        for name, r in strategies.items())
    perf = []
    for tag, model_run in models.items():
        for arm in ("base", "bfs", "agent"):
            if arm == "agent":
                r = model_run["agent"]
                execution, elapsed = r["any_executed"], r["p95_seconds"]
            else:
                r = model_run["direct"][arm]
                execution, elapsed = r["executed"], r["p95_ms"] / 1000
            perf.append(f"| {tag} / {arm} | {execution} | {r['replay']['checked']} | {r['correct']} | "
                        f"{r['mean_tokens']:.2f} | {elapsed:.3f} |")
    rows = "\n".join(perf)
    gains = "\n".join("| " + uid + " | " + " | ".join("是" if item[k] else "否"
                      for k in ("full_db", "base", "bfs", "agent")) + " |" for uid, item in gain.items())
    fault, repair = out["historical_faults"], out["historical_repair"]
    return f"""# AskData 第一阶段历史审计

[机器可读核对结果](audit.json) · [审计脚本](audit.py) · [第一阶段报告](../docs/二次开发与消融实验.md) · [历史清单](../evaluation/results/manifest.json)

**可复现的收益在检索层。** 36 道至少涉及三张表的问题，找齐全部参考表从 {base['multihop']}/36 到 {bfs['multihop']}/36。动态策略按每题相同数量随机补表，期望已达 {stats['dynamic_random_multihop']:.2f}/36。10 道新找齐表的题里，8B 单轮只有 T030 从不匹配转为匹配。旧测试题已供错误分析使用，不适合作为下一轮盲测。

## 1　复现和证据边界

在项目根目录执行，Python 3.10+ 标准库即可。

~~~powershell
& .\.venv\Scripts\python.exe -B phase2/audit.py
~~~

脚本只更新本目录的 audit.json 和本报告。它不读取 .env、不加载业务模块、不调用模型，不重跑负载或故障测试。只读 SQLite 使用 mode=ro、immutable、query_only 和授权回调，排序临时数据放在内存。请使用未变更的随附数据库。复算 SQLite 版本为 {identity['sqlite']}。

- 固定清单 SHA-256 为 `{identity['manifest_sha256']}`。库和题库哈希见 audit.json 的 identity。清单只覆盖第一阶段列入的文件，新增文件不计。工作区 {identity['sources']} 个清单源码及数据文件中有 {len(identity['source_drift'])} 个与清单不同，具体见 source_drift。原有 {identity['results']} 个结果文件均核对通过。若历史数据或结果变更，脚本停止，避免混用版本。
- 若存在 [归档](snapshots/phase1.zip)，同时逐项核对源码、结果及 {identity['upstream']} 个上游后端文件。本次归档核对 {identity['archived_verified']} 项。签名在历史运行结束后生成，无法证明每次请求的模型、提示和源码都与清单完全一致。
- [题库](../evaluation/data/cases.jsonl) 含 {data['dev']} 道开发题、{data['test']} 道测试题，另有 {data['ambiguous']} 道歧义题不进入 SQL 分母。{data['gold_verified_both']} 条参考 SQL 在普通和反向无序扫描下均与保存行完全一致。{data['unique_questions']} 个唯一问句、{data['unique_sql']} 个唯一 SQL、{data['unique_shapes']} 个常量归一化模板。开发与测试中完全相同的答案有 {len(data['same_answer'])} 个。旧 [数据记录](../evaluation/results/dataset.json) 仅列出 {len(data['historical_independent_checks'])} 道用 Python 另算的题。自动复现不能证明自然语言和标签完全等价。
- {len(data['structural_overlap']['tables'])}/60 题的表集合与某道开发题相同。T031 与 D014 还共用字段集合。按 [单轮脚本](../evaluation/generate.py) 第 36–39、80–86 行和 [Agent 脚本](../evaluation/agent.py) 第 49–60 行，推理入口用问句及实际检索上下文，未见直接传入参考答案。无法排除模板近似、先验知识及人工选题影响。单库英文合成题均为 1–5 行，没有空结果，尚未覆盖真实业务分布。

## 2　表覆盖增加了多少，带来多少额外上下文

由 [逐题检索日志](../evaluation/results/retrieval_test_details.json) 重算。按题取平均，找齐表示参考 SQL 依赖表的集合被包含，找齐边只核对有向表对。字段召回看建图前的命中列表，图扩展可增加表，无法改变该字段指标。图大小计 UTF-8 字节。表精确率按参考表命中数除以图中表数计算。

| 策略 | 找齐表 /60 | 三表以上 /36 | 找齐边 /48 | 表精确率 | 字段召回 | 平均图字节 |
|---|---:|---:|---:|---:|---:|---:|
{coverage}

base 到 base_bfs 新增 {bfs['added']} 次表引用，平均图大小增长 {bfs['schema_bytes'] / base['schema_bytes'] - 1:.1%}。base_bfs、wider_bfs、rewrite_bfs 分别有 {full['base_bfs']}、{full['wider_bfs']}、{full['rewrite_bfs']} 题直接给齐 11 张表。按各题未舍入表精确率及缺表计数反推图中的表数，并以 8B 原图和补表日志交叉核对基础组。两模型单轮检索种子、补入表均逐题与历史检索日志一致。

同一批 60 道题，RRF 到 base 有 {pairs['rrf_to_base']['same_set']} 题仅顺序变化，base 到 old_retry 有 {pairs['base_to_old_retry']['same_order']} 题字段及顺序不变，wider2 到 rewrite 有 {pairs['wider2_to_rewrite']['same_order']} 题不变。扩容是 [检索脚本](../evaluation/retrieval.py) 第 61–73 行强制注入的失败级别。真实 Agent 没有触发检索回调。

**事后等量对照。** 设未选表 N 张、仍缺 m 张、BFS 添加 d 张。等概率无放回抽取 d 张，全部命中概率为 C(N−m,d−m) / C(N,d)，d 小于 m 时为零。对逐题概率求和得动态策略随机期望 {stats['dynamic_random']:.3f}/60，三表及以上 {stats['dynamic_random_multihop']:.3f}/36。逐题 N、m、d 见 audit.json 的 retrieval.dynamic。旧 [固定上限对照](../evaluation/controls.py) 最多取 8 个字段，随机期望 {stats['fixed_k8_random']:.3f}/60，BFS 为 36/60。两种候选规模应分开比较。均未匹配字节和提示中表的顺序，不等于模型效果。

### 新找齐表的十道题

| 编号 | 补齐整库 | 8B 原图匹配 | 8B 补表匹配 | 8B Agent 匹配 |
|---|---|---|---|---|
{gains}

其中 {sum(v['full_db'] for v in gain.values())} 题补到整库。T057 原图未列出 Track，8B 自行写入该表并匹配。T016、T017、T041 的原图已覆盖全部参考表，单轮补表后才匹配。T048 的 Agent 匹配已被历史反例推翻。

## 3　逐条重放留存的可执行预测

[单轮明细](../evaluation/results/generation_test_llama3.jsonl) 和 [Agent 明细](../evaluation/results/agent_test_llama3.jsonl) 各 60 题，每个模型都核对题号、汇总、模型摘要和计分。只重放历史成功执行的单轮预测及 Agent 最终放行 SQL，所有可重放项均与历史匹配标志一致。复算使用 SQLite 返回行，最多取 101 行，因为参考结果最多 5 行。按 [原计分规则](../evaluation/common.py) 第 27–33 行保留列序和重复次数，浮点保留六位小数，要求排序的题逐行比较。未重新测试执行器策略、字节与时间限制，也未评价摘要。

| 模型与条件 | 曾执行 /60 | 重放数 | 匹配 /60 | 原日志平均 Token | 原 P95 秒 |
|---|---:|---:|---:|---:|---:|
{rows}

8B 单轮从未匹配变为匹配的题是 {'、'.join(direct['paired']['gains'])}，失去匹配的题是 {'、'.join(direct['paired']['losses'])}。双侧精确 McNemar 检验 p={direct['paired']['p_exact']:.4f}。表覆盖的 10 增 0 减 p={pairs['base_to_base_bfs']['p_exact']:.5f}。同一数据库内题目可能相关，多重比较未校正，结果仅用于探索。{direct['same_tables']} 题补前后表相同，仍有 8B 的 {'、'.join(direct['sql_diff_same_tables'])} 和 1B 的 {'、'.join(models['gemma3:1b']['direct']['sql_diff_same_tables'])} 输出文本不同。

单轮使用 /api/generate、seed 42、输出上限 320，计时从拼好提示后开始。Agent 通过 [本地聊天适配](../backend/core/llm.py) 第 25–30、110–131 行，编码角色默认上限 2048，整条管线计时包含规划、检索、重试与摘要。8B 共 {agent['calls']} 次调用，含 {agent['estimated_tokens']} 个估计 Token。1B 共 {models['gemma3:1b']['agent']['calls']} 次调用，含 {models['gemma3:1b']['agent']['estimated_tokens']} 个估计 Token。P95 按排序后第 ceil(0.95n) 项取值。不能把条件差异全部归给某个模块，或把耗时当线上延迟。

### 新反例与旧反例分开

T013 要求按编号升序，两份 8B 单轮 SQL 都没写 ORDER BY。单独打开只读连接并设置 PRAGMA reverse_unordered_selects=ON。{order_result}补表组反向失配题为 {'、'.join(direct['bfs']['replay']['reversed_mismatch']) or '无'}。参考 SQL 顺序不变。T026、T039 也缺少显式排序，本次反转未推翻。反向扫描只能揭示部分顺序依赖，不能证明其他结果等价。

旧 [八项定向扰动](../evaluation/results/audit_matches.json) 由观察输出后挑选。本次只核对明细和汇总，未修改或创建数据库副本。其中 8B Agent 至少有 T011、T019、T032、T048 四题原库匹配却不满足业务要求。未推翻的预测也未经完整语义验证。不能据此发布修正后准确率。

## 4　Judge 和修复链路

- 8B 在 {agent['any_executed']} 道题曾成功执行，逐轮合计成功执行 {agent['attempts']['executed']} 次，另有 {agent['attempts']['sql_execution']} 次执行错误、{agent['attempts']['sql_policy']} 次策略拒绝、{agent['attempts']['repeated_sql']} 次重复。最终接受 {agent['accepted']} 题，其中 {agent['accepted_not_matching']} 题不匹配，含 {agent['accepted_truncated']} 题截断。放行后不匹配的占比为 {agent['accepted_not_matching']/agent['accepted']:.2%}，分母是放行数，不能解释成全部错误中被放行的比例。
- {len(agent['callback_ids'])} 题共 {sum(agent['callback_types'].values())} 次 Judge 回调，最终仅 {'、'.join(agent['callback_accepted'])} 放行，匹配 {len(agent['callback_matched'])} 题。生成多于一次的 {agent['repaired_correct_of_retried'][1]} 题里，只有 {'、'.join(agent['retried_matched'])} 最终匹配，两题都无 Judge 回调，且都被历史反例推翻。没有证据表明这两题是 Judge 修好的。
- {'、'.join(agent['executed_without_sql'])} 共 {len(agent['executed_without_sql'])} 题成功执行过，但没留下最终 SQL。原 [Agent 记录脚本](../evaluation/agent.py) 第 51–61 行只保存最终结果和阶段事件。生成摘要后才记为接受，无法逐次审计 Judge 误放与误拒。历史 [README](../README.md) 第 30、88 行提及完整轨迹和上游升级，实际 [验证器](../backend/validation/result_validator.py) 第 97–103 行只展示前 10 行，[回滚逻辑](../backend/validation/full_repair.py) 第 113–123 行按模型反馈选择模块，不保证上移。

## 5　只核对历史记录的工程实验

- [同一客户数问题的 12 组脚本](../evaluation/results/repair_checks.json) 重新汇总各场景，执行从 {repair['original']['executions']} 到 {repair['guarded']['executions']} 次，失败执行送 Judge 从 8 到 0 次，但答对从 {repair['original']['correct_answer']} 到 {repair['guarded']['correct_answer']} 次。原控制流和现控制流共用同一执行器，未验证等条件原版端到端提升。
- [26 个模拟故障](../evaluation/results/faults.json) 重新汇总各场景，重试加备用与再加熔断均成功 17 个，物理调用从 {fault['retry_fallback']['calls']} 到 {fault['full']['calls']} 次。只反映脚本故障分布。另存的 [SQL 规则](../evaluation/results/sql_checks.json) 和 [并发准入](../evaluation/results/load.json) 分别记录 12/12 合法放行、16/16 受限拒绝，以及 24 个模拟请求中 4 个进入、20 个返回 429，恢复后 4/4 进入。以上不能外推到生产安全率、费用或吞吐。

**下次运行的记录要求。** 旧 [单轮脚本](../evaluation/generate.py) 第 36–46、68–78 行按 ID 续跑，策略失败可能丢失 SQL，模型请求失败可能中止整轮。Agent 续跑仅额外核对模型摘要。默认输出同名覆盖。建议以独立运行目录保存冻结题集、代码、模型、提示、检索及预算指纹，逐轮记录候选、执行、判定、回调、截断、失败与时延。新盲测前冻结比较和扰动规则，按相同调用和上下文预算再做因果对照。
"""


def main():
    out = audit()
    content = markdown(out)
    (HERE / "audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False)
                                     + "\n", encoding="utf-8", newline="\n")
    (HERE / "历史审计.md").write_text(content, encoding="utf-8", newline="\n")
    print("Verified phase-one evidence. Wrote phase2/audit.json and the Markdown report.")


if __name__ == "__main__":
    main()
