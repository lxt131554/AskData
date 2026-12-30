"""Project phase-one test logs to semantic inputs, without invoking inference.

Run with python -B -m phase2.legacy from the project root. The run folders
contain imported scores only. They are not phase2.score raw trace folders.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from phase2 import semantic
from phase2.audit import MANIFEST_HASH, ROOT, RESULTS, HERE, require


MODELS = (("legacy1b", "gemma3:1b", ""), ("legacy8b", "llama3:8b", "_llama3"))
GROUPS = {"D": "base", "E": "bfs", "H": "agent"}


def checked(path, expected):
    blob = path.read_bytes()
    require(sha256(blob).hexdigest() == expected, f"Modified phase-one input: {path}")
    return blob.decode("utf-8-sig")


def encode(obj, indent=None):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=indent) + "\n"


def export(name, tag, suffix, manifest, ids):
    inputs = {}

    def load(file):
        inputs[file] = manifest["results_sha256"][file]
        text = checked(RESULTS / file, inputs[file])
        if file.endswith(".jsonl"):
            data = list(map(json.loads, text.splitlines()))
            require([r["id"] for r in data] == ids, f"Unexpected case IDs in {file}")
            return data
        return json.loads(text)

    direct_name = "generation_test" + suffix
    agent_name = "agent_test" + suffix
    direct, agent = load(direct_name + ".jsonl"), load(agent_name + ".jsonl")
    ds, ag = load(direct_name + ".json"), load(agent_name + ".json")
    digest = manifest["ollama_model_sha256"][tag]
    require(ds["model"] == ag["model"] == digest and all(r["digest"] == digest for r in agent),
            f"Historical model mismatch for {tag}")
    run = dict(
        provider="Ollama · 第一阶段历史记录，仅离线导入", model=tag, split="test",
        protocol="phase1-import-v1", imported=True, fresh_inference=False,
        purpose="semantic-only", groups=list(GROUPS), ids=ids, group_mapping=GROUPS,
        warning="D/E/H 只标注旧 base/bfs/agent。旧协议与第二阶段调用、提示和预算不同。"
                "本目录无 raw.jsonl，请勿运行 phase2.score 或并入第二阶段正式实验。",
        direct=dict(endpoint="/api/generate", seed=42, num_predict=320, num_ctx=4096,
                    timing="generation and execution only"),
        agent=dict(endpoint="/v1", default_coder_cap=2048,
                   timing="full pipeline; only final accepted SQL available"),
        model_sha256=digest, db_sha256=manifest["database_sha256"],
        cases_sha256=manifest["source_sha256"]["evaluation/data/cases.jsonl"],
        manifest_sha256=MANIFEST_HASH, historical_results_sha256=inputs,
        importer_sha256=semantic.digest(Path(__file__)), semantic_sha256=semantic.digest(Path(semantic.__file__)),
    )
    scores = []
    for group, arm in GROUPS.items():
        is_agent = arm == "agent"
        source = (agent_name if is_agent else direct_name) + ".jsonl"
        selected = agent if is_agent else [r[arm] for r in direct]
        total = ag["all"] if is_agent else ds["all"][arm]
        require(len(selected) == total["n"] == len(ids), source)
        require(sum(r["correct"] for r in selected) == total["correct"], source)
        for line, (uid, r) in enumerate(zip(ids, selected), 1):
            require(uid == r["id"] and type(r["correct"]) is bool, uid)
            accepted = r["accepted"] if is_agent else r["executed"]
            require(not r["correct"] or (accepted and r["sql"] and not r.get("truncated")), uid)
            # Keep every historical failure in the denominator. Never fabricate
            # per-attempt SQL, first-match labels or missing token breakdowns.
            scores.append(dict(id=uid, group=group, historical_arm=arm,
                               final=r["correct"], sql=r["sql"] or "", accepted=accepted,
                               any_executed=r["executed"], truncated=r.get("truncated"),
                               source="evaluation/results/" + source, line=line))

    directory = HERE / "runs" / name
    directory.mkdir(parents=True, exist_ok=True)
    require(directory.resolve() == HERE / "runs" / name, "Unexpected output path")
    require(not (directory / "raw.jsonl").exists(), "Refuse to overwrite a live run")
    (directory / "run.json").write_bytes(encode(run, indent=2).encode("utf-8"))
    (directory / "scores.jsonl").write_bytes("".join(map(encode, scores)).encode("utf-8"))
    semantic.main(directory)
    rows = [json.loads(line) for line in (directory / "semantic.jsonl").read_text(encoding="utf-8").splitlines()]
    require([(r["id"], r["group"], r["final"]) for r in rows] ==
            [(r["id"], r["group"], r["final"]) for r in scores], "Semantic output incomplete")
    return rows


def summarize(runs, previous):
    table, example = [], []
    for name, tag, suffix in MODELS:
        for group, arm in GROUPS.items():
            rows = [r for r in runs[name] if r["group"] == group]
            counts = Counter(r["status"] for r in rows)
            matched = sum(r["final"] for r in rows)
            key = ("agent_test" if group == "H" else "generation_test") + suffix + "/" + arm
            historical = set(previous["summary"][key]["disproved"])
            flagged = {r["id"] for r in rows if r["status"] == "disproved"}
            require(historical <= flagged, f"Previously disproved item now survives: {key}")
            passed = counts["survived"]
            table.append(f"| [{tag}](runs/{name}/semantic.md) | {group} · {arm} | "
                         f"{matched}/{len(rows)} | {len(flagged)} | {counts['untested']} | "
                         f"{passed}/{len(rows)} ({passed/len(rows):.2%}) | "
                         f"{'、'.join(sorted(flagged)) or '无'} | {'、'.join(sorted(flagged-historical)) or '无'} |")
            if name == "legacy8b":
                for row in rows:
                    for check in row["checks"]:
                        if (group == "E" and row["id"] == "T013" and check["variant"] == "reverse"
                                or row["id"] == "T026" and check["variant"] == "catalog"):
                            expected = [x[0] for x in check["expected"]]
                            actual = [x[0] for x in check["actual"]]
                            example.append(f"- 8B {group} 组 {row['id']} 的 {check['variant']} 检查中，参考结果首列为 "
                                           f"`{expected}`，实际首列为 `{actual}`。")
    return f"""# AskData 第一阶段存量预测的语义复核

本次只导入第一阶段两个本地模型的 360 条历史记录，每组仍是原来的 60 道英文题。没有调用模型。D、E、H 依次对应原图单轮、BFS 补表单轮、完整 Agent，字母仅为索引。旧单轮使用 /api/generate，旧 Agent 通过 /v1 以不同预算运行，不与第二阶段新协议合并。

| 历史模型 | 旧组 | 原库匹配 | 已证伪 | 未测完 | 通过有限反例 | 证伪题号 | 相比旧复查新增 |
|---|---|---:|---:|---:|---:|---|---|
{chr(10).join(table)}

**如何读表。** 原库匹配后才做扰动，拒答、失败和不匹配题仍计入 60 题分母。一题多项失配只扣一次。通过要求每项适用检查都执行完且结果一致。没有检测到差异不代表 SQL 语义正确。1B 完整 Agent 没有原库匹配，因此没有进入反例复核的题。增量相对 [历史定向复查](../evaluation/results/audit_matches.json) 按同组题号计算。

## 两个新增反例

{chr(10).join(example)}

T013 要求升序，旧单轮 SQL 没有显式排序，反向扫描暴露了顺序依赖。T026 要求专辑名称唯一且按字母排序，目录副本加入同一专辑的多条 Opera 曲目和另一张专辑后，D 重复且乱序，E 去重但乱序，H 去重并显式排序。完整 Agent 的 T011、T019、T032、T048 仍被推翻。历史事后选题、共享参考 SQL、单库和有限扰动均限制结论，不能作为独立语义准确率。

## 复算与核对

项目根目录运行 `.\\.venv\\Scripts\\python.exe -B -m phase2.legacy`。脚本核对历史清单、题库、模型摘要和逐题原始文件哈希，调用 [反例脚本](semantic.py) 在临时副本上构造 sales、catalog 及按题适用的变体。有序题另做只读反向扫描。源库哈希前后复核。重跑仅覆盖两个 legacy 目录的派生文件和本报告。

- Gemma 3 1B [协议](runs/legacy1b/run.json) · [题号与来源行](runs/legacy1b/scores.jsonl) · [反例明细](runs/legacy1b/semantic.jsonl)
- Llama 3 8B [协议](runs/legacy8b/run.json) · [题号与来源行](runs/legacy8b/scores.jsonl) · [反例明细](runs/legacy8b/semantic.jsonl)

scores.jsonl 只做历史结果转录。旧 Agent 没保留全部候选，单轮没有逐条记录截断状态，未知值留空。请勿对这两个目录运行 phase2.score。其他检索和调用边界见 [历史审计](历史审计.md)。
"""


def main():
    manifest = json.loads(checked(RESULTS / "manifest.json", MANIFEST_HASH))
    path = "evaluation/data/cases.jsonl"
    cases = map(json.loads, checked(ROOT / path, manifest["source_sha256"][path]).splitlines())
    ids = [r["id"] for r in cases if r["split"] == "test"]
    require(len(ids) == len(set(ids)) == 60, "Unexpected test set")
    previous = json.loads(checked(RESULTS / "audit_matches.json", manifest["results_sha256"]["audit_matches.json"]))
    runs = {name: export(name, tag, suffix, manifest, ids) for name, tag, suffix in MODELS}
    (HERE / "存量语义复核.md").write_bytes(summarize(runs, previous).encode("utf-8"))


if __name__ == "__main__":
    main()
