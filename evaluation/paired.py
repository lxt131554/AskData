"""Join every held-out question across model runs and verify the recorded scores."""
import csv
import json
from collections import Counter
from math import comb
from statistics import mean

from backend.sql.sql_executor import execute_sql
from evaluation.common import cases, OUT, save, matches
from evaluation.data.build import require


def read(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf8"))


def rows(name):
    return [json.loads(line) for line in (OUT / f"{name}.jsonl").read_text(encoding="utf8").splitlines()]


def paired(data, key1, key2):
    wins = [uid for uid, before, after in data if not before and after]
    losses = [uid for uid, before, after in data if before and not after]
    n = len(wins) + len(losses)
    small = min(len(wins), len(losses))
    p = min(1., 2 * sum(comb(n, k) for k in range(small + 1)) / 2**n)
    return dict(before=key1, after=key2, pairs=len(data), improved=wins, regressed=losses,
                difference_pp=round((len(wins) - len(losses)) * 100 / len(data), 3),
                exact_mcnemar_two_sided=round(p, 7))


def result(case, record, executable):
    if not executable:
        require(not record["correct"], case["id"])
        return ""
    current = execute_sql(record["sql"])
    require(current["success"] and matches(case, current) == record["correct"], case["id"])
    return json.dumps(current["rows"][:5], ensure_ascii=False)


def main():
    data = cases()
    ids = [q["id"] for q in data]
    log = read("retrieval_test_details")
    for name, rr in log.items():
        require(ids == [r["id"] for r in rr], name)
    summary = {"note": "Two-sided exact binomial test on discordant pairs. Exploratory, single schema, "
                       "dependent questions and multiple comparisons, no multiplicity correction."}
    for left, right in [("base", "base_bfs"), ("old_retry", "wider"), ("wider2", "rewrite")]:
        pairs = [(a["id"], a["all_tables"], b["all_tables"]) for a, b in zip(log[left], log[right])]
        summary[left + "_vs_" + right] = paired(pairs, left, right)
    matrix = []
    for tag, model in [("", "Gemma 3 1B"), ("_llama3", "Llama 3 8B")]:
        generation, agent = "generation_test" + tag, "agent_test" + tag
        g, a = rows(generation), rows(agent)
        require(ids == [r["id"] for r in g] == [r["id"] for r in a], model)
        require(read(generation)["model"] == read(agent)["model"] and
                all(r["digest"] == read(agent)["model"] for r in a), model)
        same = [r for r in g if not r["bfs"]["bridge"]]
        s = {"same_graph_count": len(same),
             "same_graph_different_sql": [r["id"] for r in same if r["base"]["sql"] != r["bfs"]["sql"]],
             "agent_errors": dict(Counter(e["exception_type"] for r in a for e in r["trace"] if "exception_type" in e)),
             "callbacks": dict(Counter(m for r in a for m in r["callbacks"])),
             "agent_match_ids": [r["id"] for r in a if r["correct"]]}
        for metric in ("executed", "correct"):
            s[metric] = paired([(r["id"], r["base"][metric], r["bfs"][metric]) for r in g], "base", "bfs")
            for k in ("base", "bfs"):
                require(sum(r[k][metric] for r in g) == read(generation)["all"][k][metric], model)
        s["any_match"] = paired([(r["id"], r["bfs"]["correct"], run["correct"]) for r, run in zip(g, a)],
                                "one_call_bfs", "full_agent")
        require(sum(r["correct"] for r in a) == read(agent)["all"]["correct"], agent)
        s["mean_calls_accepted"] = round(mean(r["metrics"]["calls"] for r in a if r["accepted"]), 3) if any(
            r["accepted"] for r in a) else None
        summary[model] = s
        for i, (q, direct, run) in enumerate(zip(data, g, a)):
            pre, post = log["base"][i], log["base_bfs"][i]
            require(direct["seeds"] == pre["fields"] and direct["bfs"]["bridge"] == post["added"], q["id"])
            row = {"题号": q["id"], "模型": model, "英文问题": q["question"], "表数": len(q["tables"]),
                   "标准SQL": q["sql"], "标准结果": json.dumps(q["expected"], ensure_ascii=False),
                   "原缺表": ",".join(pre["missing"]), "补入表": ",".join(post["added"]),
                   "仍缺表": ",".join(post["missing"]), "补前字节": pre["schema_bytes"],
                   "补后字节": post["schema_bytes"]}
            for k, label in [("base", "单轮原图"), ("bfs", "单轮补表")]:
                r = direct[k]
                row.update({label+"可执行": int(r["executed"]), label+"匹配": int(r["correct"]),
                            label+"SQL": r["sql"], label+"前5行": result(q, r, r["executed"]),
                            label+"错误": r["code"], label+"毫秒": r["ms"],
                            label+"Token": r["input_tokens"]+r["output_tokens"]})
            row.update({"Agent退出": run["exit"], "Agent匹配": int(run["correct"]),
                        "Agent放行SQL": run["sql"], "Agent前5行": result(q, run, run["accepted"]),
                        "Agent截断": int(run["truncated"]), "Agent调用": run["metrics"]["calls"],
                        "Agent秒": run["metrics"]["elapsed_s"], "AgentToken": run["metrics"]["tokens"],
                        "其中估算Token": run["metrics"]["estimated_tokens"]})
            # Treat text as text when Excel opens the CSV.
            matrix.append({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                           else v for k, v in row.items()})
    save("paired.json", summary)
    with (OUT / "逐题对照.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=matrix[0].keys())
        writer.writeheader()
        writer.writerows(matrix)
    print(len(matrix), "rows exported")


if __name__ == "__main__":
    main()

