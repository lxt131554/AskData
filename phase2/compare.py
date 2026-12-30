"""Matched P0 analyses. Work only with complete exports; never change inference."""
import argparse
from collections import Counter
from hashlib import sha256
from math import ceil
import json
from pathlib import Path
from evaluation.common import cases
from evaluation.data.build import require
from evaluation.paired import paired
from phase2.prepare import ROOT, P, digest, verify
from phase2 import probes, semantic
from phase2.score import score_run


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p, data):
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def key(r):
    return r['id'],r['group']


def recorded_source(spec, name):
    if name.startswith(".models/"):
        return ROOT/name
    if spec["version"]=="4bbbc0a0d4a67abb5915220ca4d6df651677a06371420a6beff189a9edbb5ae5":
        # Standalone release includes the exact P0 sources checked by align().
        return ROOT/"archive"/"frozen-P0"/name
    if spec["version"]=="b7efee3e4b0ec2e128e098000713bbbfee54355323ce7258e7e06429c3ab90c8" and name in {
            "backend/cot/cot_generator.py", "backend/validation/full_repair.py",
            "backend/validation/result_validator.py", "phase2/bench.py", "phase2/bailian.py"}:
        return ROOT/"evidence/cloud_review/prior"/name
    return ROOT/name


def align(folder, spec, raw):
    ledger = probes.read(folder/"dispatch.jsonl")
    require([r["number"] for r in ledger]==list(range(1,len(ledger)+1)), "ledger gap")
    lost = []
    marker = folder/"interruption.json"
    if marker.exists():
        rec = read(marker)
        for stem in ("dispatch","raw"):
            pre = (folder/(stem+".jsonl")).read_bytes()[:rec[stem+"_bytes"]]
            require(sha256(pre).hexdigest()==rec[stem+"_sha256"],"prefix changed")
        lost = rec["orphan_dispatches"]
        require(all(ledger[x["number"]-1]==x for x in lost),"missing interruption evidence")
    numbers = {x["number"] for x in lost}
    sent = [tuple(x["key"]) for x in ledger if x["number"] not in numbers]
    require(sent==[key(r) for r in raw for _ in r["calls"]], "dispatch order or count mismatch")
    require(all(r["version"]==spec["version"] for r in raw),"mixed inference versions")
    require(all(digest(recorded_source(spec,k))==v
                for k,v in spec["sources"].items()),"inference files changed")
    require(sha256(json.dumps(spec["sources"],sort_keys=True).encode()).hexdigest()==spec["version"],
            "inference version mismatch")
    for r in raw:
        for a in r["attempts"]:
            require(r["calls"][a["call"]-1]["role"]=="coder","misattributed attempt")
    require(len(raw)==len({key(r) for r in raw})==len(spec["groups"])*len(spec["ids"]),"incomplete")
    calls = [c for r in raw for c in r["calls"]]
    return dict(rows=len(raw),calls=len(sent),dispatches=len(ledger),orphan=len(lost),
        input_known=sum(c["input_tokens"] or 0 for c in calls),
        output_known=sum(c["output_tokens"] or 0 for c in calls),
        unknown_calls=sum(c["input_tokens"] is None or c["output_tokens"] is None for c in calls),
        finish=dict(Counter(c.get("finish") or "error" for c in calls)),
        max_context=max((sum((c[k] or 0) for k in ("input_tokens","output_tokens")) for c in calls),default=0),
        started=spec["started_utc"],ended=raw[-1]["end"],raw_hash=digest(folder/"raw.jsonl"),
        ledger_hash=digest(folder/"dispatch.jsonl"),version=spec["version"])


def median_lower(values):
    return sorted(values)[ceil(len(values)/2)-1] if values else None


def joined_status(base, extra):
    second = {key(r):r["checks"][0] for case in extra for r in case["details"]}
    out = {}
    for r in base:
        result=r["status"]
        if key(r) in second and second[key(r)]["matched"] is False:
            result="disproved"
        out[key(r)]=result
    return out


def matched(ids, left, right, label1, label2):
    return paired([(i,bool(left(i)),bool(right(i))) for i in ids],label1,label2)


def prefixes(records, score):
    """Read observed traces, no speculative decoding or second invocation."""
    out = {}
    for stage in ("first_sql","first_executed","delivered"):
        calls, hits = [], []
        for r in records:
            s=score[key(r)]
            attempts=list(zip(r["attempts"],s["outcomes"]))
            stop = next(((a["call"],b["matched"]) for a,b in attempts
                         if stage=="first_sql" or (stage=="first_executed" and b["executed"])),None)
            n,hit=stop or (len(r["calls"]), s["final"] if stage=="delivered" else False)
            if hit:
                hits.append(r["id"])
            calls.extend(r["calls"][:n])
        out[stage]=dict(matched=hits,calls=len(calls),
            tokens_known=sum((c["input_tokens"] or 0)+(c["output_tokens"] or 0) for c in calls),
            calls_no_usage=sum(c["input_tokens"] is None or c["output_tokens"] is None for c in calls))
    return out


def contrast(folder):
    verify(inputs_only=True)
    spec=read(folder/"run.json")
    questions={c["id"]:c for c in cases("test")}
    require(spec["split"]=="test" and list(questions)==spec["ids"],"expected complete 60-question test")
    raw=probes.read(folder/"raw.jsonl")
    integrity=align(folder,spec,raw)
    summary=score_run(folder)
    require(summary['complete'],"unfinished")
    semantic.main(folder)
    probes.main(folder)
    candidate={key(r):r for r in raw}
    score={key(r):r for r in probes.read(folder/"scores.jsonl")}
    base=probes.read(folder/"semantic.jsonl")
    late=read(folder/"probes.json")
    status=joined_status(base,late)
    ids, groups=spec["ids"],sorted(spec["groups"])
    require(set(candidate)==set(score)==set(status), "unaligned data")
    first=[]
    for (uid,g),r in candidate.items():
        s=score[uid,g]
        first.append(dict(id=uid,group=g,final=s["first"],sql=r["attempts"][0]["sql"] if s["first"] else ""))
    first_base=semantic.audit(spec,first)
    first_late=probes.replay(first_base)
    first_status=joined_status(first_base,first_late)
    save(folder/"first_checks.json",dict(base=first_base,extra=first_late))
    comparison=dict(integrity=integrity,groups={},paired={})
    for g in groups:
        selected=[r for r in raw if r["group"]==g]
        subset=[score[i,g] for i in ids]
        primary=summary["groups"][g]["all"]
        def select(cond):
            return [i for i in ids if cond(score[i,g])]
        def callbacks(s):
            return any(a["verdict"]=="fail" for a in s["outcomes"])
        def passed(s):
            return s["accepted"] and not s["final"]
        by_first = matched(ids,lambda i:score[i,g]["first"],lambda i:score[i,g]["final"],"first","last")
        by_check = matched(ids,lambda i:first_status[i,g]=="survived",
                           lambda i:status[i,g]=="survived","first","last")
        adjacent=[r["id"] for n,r in enumerate(raw) if n and r["group"]==g and raw[n-1]["id"]==r["id"]
                  and raw[n-1]["group"]=={"H":"G","G":"F","D":"C"}.get(g)]
        prefill={r["id"]:sum(c["prefill_ns"] for c in r["calls"])/1e9 for r in selected
                 if r["calls"] and all(c.get("prefill_ns") is not None for c in r["calls"])}
        tested=[a for r in selected for a in r["attempts"]]
        block=dict(all=primary,by_first=by_first,by_check=by_check,prefixes=prefixes(selected,score),
              first_survived=[i for i in ids if first_status[i,g]=="survived"],
              first_disproved=[i for i in ids if first_status[i,g]=="disproved"],
              survived=[i for i in ids if status[i,g]=="survived"],
              disproved=[i for i in ids if status[i,g]=="disproved"],
              failed_despite_tables=select(lambda s:s["all_tables"] and not s["final"]),
              accepted_wrong_despite_tables=select(lambda s:passed(s) and s["all_tables"]),
              all_eleven=select(lambda s:s["tables"]==11),
              accepted_truncated=select(lambda s:s["accepted"] and s["outcomes"] and s["outcomes"][-1]["truncated"]),
              rejected_by_validator=select(callbacks),matched_after_rejection=select(lambda s:callbacks(s) and s["final"]),
              reexec_after_sql_error=[r["id"] for r in selected if len(r["attempts"])>1 and r["attempts"][0]["error"]=="sql_execution"],
              matched_after_sql_error=[r["id"] for r in selected if len(r["attempts"])>1 and r["attempts"][0]["error"]=="sql_execution" and score[key(r)]["final"]],
              all_attempts=len(tested),executed_attempts=sum(a["executed"] for a in tested),
              calls_max=max(r["calls"] for r in subset),tokens_known=primary["known_input_tokens"]+primary["known_output_tokens"],
              stage_retries=sum(r.get("metrics",{}).get("retries",0) for r in selected),
              fallbacks=sum(r.get("metrics",{}).get("fallbacks",0) for r in selected),
              adjacent=adjacent,prefill_p50_s=median_lower(list(prefill.values())),
              adjacent_prefill_p50_s=median_lower([v for i,v in prefill.items() if i in adjacent]),
              other_prefill_p50_s=median_lower([v for i,v in prefill.items() if i not in adjacent]),
              difficulties={})
        for level in ("easy","medium","hard"):
            keys=[i for i in ids if questions[i]["difficulty"]==level]
            block["difficulties"][level]=dict(n=len(keys),final=sum(score[i,g]["final"] for i in keys),
                  coverage=sum(score[i,g]["all_tables"] for i in keys),
                  survived=sum(status[i,g]=="survived" for i in keys))
        comparison["groups"][g]=block
    for pair in ("AB","AC","AD","AE","BC","CD","DE","EF","FG","FH","GH","EH","AH","OH"):
        l,r=pair
        if l not in groups or r not in groups:
            continue
        def check(field):
            return matched(ids,lambda i:score[i,l][field],lambda i:score[i,r][field],l,r)
        same_graph=[i for i in ids if candidate[i,l]["schemas"] and candidate[i,r]["schemas"] and
                    candidate[i,l]["schemas"][0]["sha"]==candidate[i,r]["schemas"][0]["sha"]]
        common=[i for i in ids if all(candidate[i,g]["calls"] for g in (l,r)) and
                candidate[i,l]["calls"][0]["prompt_sha"]==candidate[i,r]["calls"][0]["prompt_sha"]]
        diff=[i for i in common if candidate[i,l]["calls"][0].get("content")!=candidate[i,r]["calls"][0].get("content")]
        comparison["paired"][pair]=dict(raw=check("final"),coverage=check("all_tables"),
            after_checks=matched(ids,lambda i:status[i,l]=="survived",lambda i:status[i,r]=="survived",l,r),
            same_graph=same_graph,same_first_prompt=common,output_changed=diff)
    save(folder/"comparison.json",comparison)
    render(folder,comparison)
    return comparison


def render(folder, report):
    m=report["integrity"]
    lines=["# 逐题配对与修复归因", "",
           f"正式记录 {m['rows']} 条，完成题含 {m['calls']} 次模型调用。派发账本 {m['dispatches']} 条，"
           f"其中 {m['orphan']} 条未形成完整题记录。完整记录已知输入 {m['input_known']:,}、输出 {m['output_known']:,} Token，"
           f"缺用量的完整调用 {m['unknown_calls']} 次。未完成派发不估算用量。",
           "", "同题配对。增、退分别统计由失配转匹配、由匹配转失配的题数。反例列同时应用两批检查。"
           "双侧精确 McNemar 检验只用原库匹配发生变化的题。单库题目相关、比较多组，未作多重校正，p 值仅供探索。","",
           "|对照|覆盖增/退|原库增/退|原库差值（百分点）|p|两批检查增/退|首图相同|首提示相同|同提示回复改变|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def delta(a):
        return f"{len(a['improved'])}/{len(a['regressed'])}"
    for pair,b in report["paired"].items():
        a=b["raw"]
        lines.append(f"|{pair[0]} → {pair[1]}|{delta(b['coverage'])}|{delta(a)}|{a['difference_pp']:+.2f}|"
                     f"{a['exact_mcnemar_two_sided']:.5g}|{delta(b['after_checks'])}|{len(b['same_graph'])}|"
                     f"{len(b['same_first_prompt'])}|{len(b['output_changed'])}|")
    lines += ["","首图按格式化 Schema 哈希，首提示按首次调用文本哈希。改变按原始回复逐字比较，含空格或格式变化。"
              "F/G/H 首提示为规划请求。首次输出有波动，跨组差值不能代替同一次请求内的首末比较。",
              "","## 以同一次请求为单位","","|组|原库首→末|修对 / 丢失题号|两批检查首→末|检查后增 / 退题号|执行失败后重试→匹配|Judge 退回题→匹配|放行截断|",
              "|---|---:|---|---:|---|---:|---:|---:|"]
    def detail(d):
        return " / ".join("、".join(d[x]) or "无" for x in ("improved","regressed"))
    for g,b in report["groups"].items():
        if g not in "GHO":continue
        a=b["all"]
        lines.append(f"|{g}|{a['first']}→{a['final']}|{detail(b['by_first'])}|"
          f"{len(b['first_survived'])}→{len(b['survived'])}|{detail(b['by_check'])}|"
          f"{len(b['reexec_after_sql_error'])}→{len(b['matched_after_sql_error'])}|"
          f"{len(b['rejected_by_validator'])}→{len(b['matched_after_rejection'])}|{len(b['accepted_truncated'])}|")
    lines += ["","原库首轮按第一个 SQL 候选判定，无候选、拒绝或执行失败计错。末轮必须交付。"
              "反例列只统计原库匹配且通过两批检查的题，不代表独立语义正确率。退回按去重题数，执行错误重试按首次候选错误统计。",
              "","## 同一条轨迹的阶段累计","","|组|截止点|原库匹配|累计调用|累计已知 Token|缺用量次数|",
              "|---|---|---:|---:|---:|---:|"]
    for g,b in report["groups"].items():
        if g not in "GH":
            continue
        for k,name in (("first_sql","首条候选"),("first_executed","首次执行成功"),("delivered","最终交付")):
            item=b["prefixes"][k]
            lines.append(f"|{g}|{name}|{len(item['matched'])}/60|{item['calls']}|{item['tokens_known']:,}|{item['calls_no_usage']}|")
    lines += ["","对各题截取同一次运行中的实际调用前缀。未到达该阶段的题计错并保留其全部已用调用。"
              "首次执行成功含截断，截断不计匹配。第一条可执行 SQL 后的增量含校验、回调、再生成及总结。"
              "没有实际重跑去除这些环节的流程，也不能把累计差值当成上线节省。",
              "","## 难度与生成成本","","|组|简单 /12|中等 /12|困难 /36|执行成功次数 / SQL 候选|每题最多调用|已知总 Token|提示处理 P50 秒|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g,b in report["groups"].items():
        diff="|".join(str(x["final"]) for x in b["difficulties"].values())
        p=b["prefill_p50_s"]
        time_text = f"{p:.3f}" if p is not None else "—"
        executions = f"{b['executed_attempts']}/{b['all_attempts']}" if b["all_attempts"] else "无候选"
        lines.append(f"|{g}|{diff}|{executions}|{b['calls_max']}|{b['tokens_known']:,}|{time_text}|")
    lines += ["","简单、中等、困难列为原库匹配题数，原标签恰好与一表、两表、至少三表一致。"
              "SQL 候选次数包含执行前被拦截的生成回复。无 SQL 的题在准确率分母里始终保留。"
              "提示处理时间按请求累加模型报告的 prefill_ns，分位数取最近秩，易受缓存影响。",
              "", "[逐组指标](summary.md) · [首轮反例原始值](first_checks.json) · [末轮首批反例](semantic.md) · [事后追加](probes.md) · [配对题号与账本](comparison.json)",""]
    (folder/"comparison.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    result=contrast(cli.parse_args().folder)
    print(result["integrity"])

