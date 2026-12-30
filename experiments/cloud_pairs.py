"""Paired comparison of A/D/E/F/H on the same 60 frozen questions, including the later D batch."""
import json

from evaluation.data.build import require
from evaluation.paired import paired
from phase2.bench import rows
from phase2.compare import read, save, align
from phase2.prepare import ROOT

BASE = ROOT / "evidence/dashscope"
OUT = ROOT / "evidence/cloud_review"
GROUPS = "ADEFH"
PAIRS = ("AE", "DE", "EF", "FH", "EH", "AH")


def contrast(matrix, ids, a, b, key):
    known = [u for u in ids if None not in (matrix[u,a][key], matrix[u,b][key])]
    require(bool(known), "No comparable observations for " + key)
    return dict(paired([(uid, matrix[uid,a][key], matrix[uid,b][key]) for uid in known], a, b),
                unavailable=[u for u in ids if u not in known])


def arm(r, group):
    return r["arms"][("bfs_01" if group == "D" else "core_01") + "/" + group]


def matrix_report():
    bills = read(OUT / "billing/summary.json")
    checked = read(OUT / "counter/summary.json")["groups"]
    cells, metrics, records, base = {}, {}, {}, None
    for batch in ("core_01", "bfs_01"):
        d = BASE/batch
        spec, raw = read(d/"run.json"), rows(d/"raw.jsonl")
        integrity = align(d,spec,raw)
        require(integrity == read(d/"comparison.json")["integrity"], "batch changed")
        if base:
            for k in ("model", "provider", "ids", "version", "switches",
                      "temperature", "projection", "target", "db", "sqlite", "caps", "packages", "split"):
                require(base[k] == spec[k], "not comparable: " + k)
        else:
            base = spec
        metrics.update(read(d/"metrics.json")["groups"])
        records.update({(r["id"], r["group"]): r for r in raw})
        for s in rows(d/"scores.jsonl"):
            i,g = key = s["id"],s["group"]
            require(key not in cells and s["final"] == (i in checked[g]["final"]["matched"]), "misaligned")
            cells[key] = {k:s[k] for k in ("id","group","first","final","first_executed","any_executed",
                            "accepted","all_tables","required_tables","missing_tables","bridge","exit","ms","calls")}
            c = checked[g]["final"]
            cells[key].update(kept=None if i in c["untested"] else i in c["survived"],
                              disproved=i in checked[g]["final"]["disproved"],
                              second_engine=None if i in c["secondary_incomplete"] else i in c["secondary_matched"])
    ids = base["ids"]
    require(len(ids) == 60 and set(cells)==set(records)=={(u,g) for u in ids for g in GROUPS}, "missing matrix")
    require(all(r["schemas"] and r["calls"] and r["calls"][0].get("content") for r in records.values()),
            "Missing first calls, cannot compare prompts")
    groups = {}
    for g in GROUPS:
        m, costs = metrics[g]["all"], arm(bills,g)
        require(m["calls"] == costs["calls"] and all(m["known_"+k]==costs[k]
                for k in ("input_tokens","output_tokens")), "usage discrepancy")
        groups[g] = dict(metrics=metrics[g], costs=costs, checks=checked[g]["final"])
    pairs = {p:{k:contrast(cells,ids,*p,k) for k in ("all_tables","first","final","kept","second_engine")}
             for p in PAIRS}
    def call(uid,g):
        return records[uid,g]["calls"][0]
    def first_sql(uid,g):
        attempts = records[uid,g]["attempts"]
        return attempts[0]["sql"] if attempts else None
    for p in PAIRS:
        a,b = p
        same = [i for i in ids if call(i,a)["prompt_sha"] == call(i,b)["prompt_sha"]]
        pairs[p].update(same_prompt=same, same_reply=[i for i in same if call(i,a)["content"]==call(i,b)["content"]],
                        same_first_sql=[i for i in ids if first_sql(i,a) and first_sql(i,a)==first_sql(i,b)])
    change = [i for i in ids if i not in pairs["DE"]["same_prompt"]]
    bfs = []
    for uid in ids:
        d,e = (records[uid,g]["schemas"][0] for g in "DE")
        require(set(d["tables"]) <= set(e["tables"]) and
                set(e["tables"])-set(d["tables"]) == set(e["bridge"]), "unexpected BFS change " + uid)
        bfs.append(dict(id=uid, added=sorted(set(e["tables"])-set(d["tables"])),
                        removed=sorted(set(d["tables"])-set(e["tables"])), bridge=e["bridge"],
                        different_prompt=uid in change, bytes_delta=e["bytes"]-d["bytes"],
                        D=cells[uid,"D"], E=cells[uid,"E"]))
    for k, subset in (("changed",change), ("same",pairs["DE"]["same_prompt"])):
        pairs["DE"][k] = {label:contrast(cells,subset,"D","E",label) for label in ("all_tables","final","kept")} if subset else {}
    save(OUT/"paired.json",dict(version=base["version"], groups=groups, pairs=pairs, bfs=bfs))
    (OUT/"matrix.jsonl").write_text("".join(json.dumps(dict(id=i,**{g:cells[i,g] for g in GROUPS}),
                   ensure_ascii=False,allow_nan=False)+"\n" for i in ids),encoding="utf8")
    return groups, pairs, bfs


def show(ids):
    return "、".join(ids) or "无"


def report(groups,pairs,bfs):
    lines = ["# 同题配对与 BFS 消融", "",
        "每组 60 题。按全部题计算原库匹配，需系统放行、执行成功、未截断且行值与要求的顺序匹配。"
        "执行按题计，放行失配的分母为该组放行题数。保留指通过该题适用的有限反例，仍可能存在语义错误。", "",
        "|组|首条执行|曾执行|首条匹配|最终匹配|匹配率|失配/放行|未放行|反例证伪|未完成检查|保留|≥3 表最终 /36|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g, info in groups.items():
        m, c = info["metrics"]["all"], info["checks"]
        lines.append(f"|{g}|{m['first_executed']}|{m['any_executed']}|{m['first']}|{m['final']}|"
                     f"{100*m['final_rate']:.2f}%|{m['accepted_wrong']}/{m['accepted']}|{60-m['accepted']}|"
                     f"{len(c['disproved'])}|{len(c['untested'])}|{len(c['survived'])}|{info['metrics']['multihop']['final']}|")
    lines += ["", "## 首次 Schema 与成本", "",
        "|组|参考表齐全 /60|≥3 表齐全 /36|精度|召回|F1|平均表数|平均字节|调用|Token|估价（元）|P50 / P95（秒）|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g, info in groups.items():
        m,b = info["metrics"]["all"],info["costs"]
        cost = f"{b['known_subtotal_micro_cny']/1e6:.6f}" + ("*" if b["unknown_estimates"] else "")
        tokens = f"{b['input_tokens']+b['output_tokens']:,}" + ("*" if b["unknown_usage"] else "")
        lines.append(f"|{g}|{m['all_tables']}|{info['metrics']['multihop']['all_tables']}|"
                     f"{m['table_precision']:.2%}|{m['table_recall']:.2%}|{m['table_f1']:.2%}|{m['mean_tables']:.2f}|"
                     f"{m['mean_schema_bytes']:.0f}|{m['calls']}|{tokens}|{cost}|"
                     f"{m['p50_ms']/1000:.2f} / {m['p95_ms']/1000:.2f}|")
    lines += ["","表指标逐题计算后取宏均值。参考表齐全是检索指标，部分题允许省表。延迟为串行请求的端到端最近秩分位，"
              "含模型等待。星号为已知小计。各组只列有完整题级记录的请求，含连接失败的派发。H 另有 12 次、D 另有 1 次中断前派发，"
              "无完整题级记录。预试、中断、全额占用和缺失项见[账本](billing/README.md)。", "",
              "## 配对变化", "", "|比较|标准|有效配对|新增匹配|丢失匹配|变化（百分点）|双侧 p|","|---|---|---:|---|---|---:|---:|"]
    for p,d in pairs.items():
        for k,label in (("final","原库"),("kept","保留")):
            t=d[k]
            lines.append(f"|{p[0]}→{p[1]}|{label}|{t['pairs']}|{show(t['improved'])}|{show(t['regressed'])}|"
                         f"{t['difference_pp']:+.2f}|{t['exact_mcnemar_two_sided']:.5f}|")
    fh = pairs["FH"]
    lines += ["","使用精确 McNemar 双侧检验，不做多重校正。单库、单次运行、有相似题，检验仅供探索，"
              "差异小不能证明等效。A→E 同时改变检索和图补全。E→F 同时改变规划与生成模板。"
              f"F/H 首次提示词相同 {len(fh['same_prompt'])}/60，首轮规划回复逐字相同 {len(fh['same_reply'])}/60，"
              f"首条 SQL 逐字相同 {len(fh['same_first_sql'])}/60。修复收益另看[固定 H 候选](fixed/README.md)。", "",
              "## 单独看 D→E", "",
              "D 和 E 仅切换外键图扩展，D 在核心批次之后单独运行。温度为零仍可能出现服务端差异。"
              "下表将同一提示词重复调用与真正改变输入区分开，避免将重复调用的变化归功于 BFS。", "",
              "|提示词|题数|补齐参考表|原库新增|原库丢失|保留新增|保留丢失|","|---|---:|---|---|---|---|---|"]
    for field,label in (("changed","有变化"),("same","完全相同")):
        block=pairs["DE"][field]
        if block:
            lines.append(f"|{label}|{block['final']['pairs']}|{show(block['all_tables']['improved'])}|"
                         f"{show(block['final']['improved'])}|{show(block['final']['regressed'])}|"
                         f"{show(block['kept']['improved'])}|{show(block['kept']['regressed'])}|")
    lines += ["", "|题号|增加的表|移除的表|Schema 字节变化|原库 D→E|保留 D→E|","|---|---|---|---:|---|---|"]
    for b in bfs:
        if b["different_prompt"]:
            d,e = b["D"],b["E"]
            lines.append(f"|{b['id']}|{show(b['added'])}|{show(b['removed'])}|{b['bytes_delta']:+d}|"
                         f"{int(d['final'])}→{int(e['final'])}|{d['kept']}→{e['kept']}|")
    lines += ["","[逐题五组矩阵](matrix.jsonl) · [所有配对与分层](paired.json) · [反例及两版 SQLite](counter/README.md)",""]
    (OUT/"配对与消融.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    report(*matrix_report())
