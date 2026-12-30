"""Join projections to private references only after collection. No inference."""
from collections import Counter
from itertools import combinations
import argparse
import json
import math
from pathlib import Path
import tempfile
from v21.batch import BASE,checked_rows,schedule,code_hashes
from v21.grading import Fixtures,LABELS
from v21.wallet import Wallet,Stop


def percent(values,fraction):
    values=sorted(v for v in values if v is not None)
    return values[math.ceil(len(values)*fraction)-1] if values else None


def judge_delta(row,first,grade):
    trace=row["trace"]
    gate=next((e["result_checks"] for e in trace if "result_checks" in e),{})
    eligible=gate.get("action") in ("accept","preview")
    first_decision=next((e["decision"]["verdict"] for e in trace if "decision" in e),None)
    calls=row["calls"]
    start=next((n for n,c in enumerate(calls) if c["role"]=="validator"),len(calls))
    suffix=calls[start:]
    delivered=row["response"]["success"]
    correct=first["base"]
    outcome=grade["sql"]["base"]
    known=correct is not None and eligible and start<len(calls)
    return dict(eligible=eligible,initial_decision=first_decision,first_base=correct,
        repaired=known and not correct and delivered and outcome is True,
        spoiled=known and correct and delivered and outcome is False,
        false_reject=known and correct and not delivered and first_decision=="fail",
        first_false_reject=known and correct and first_decision=="fail",
        correct_reject=known and not correct and first_decision=="fail",
        wrong_release=delivered and outcome is False,
        undelivered=not delivered and grade.get("action")!="incomplete_result",additional_calls=len(suffix),
        extra_known_tokens=sum(c.get("input",0)+c.get("output",0) for c in suffix),
        extra_known_micro_cny=sum(c.get("input",0)*12+c.get("output",0)*24 for c in suffix),
        unknown_cost_calls=sum("input" not in c for c in suffix))


def evaluate(fixtures,row):
    uid,arm=row["slot"].split("/")
    cand=row["final_sql"] or row["last_sql"]
    grade=fixtures.grade(uid,row["response"],cand)
    initial=fixtures.candidate(uid,row["first_sql"])
    return dict(slot=row["slot"],ms=row["ms"],first=initial,final_candidate=cand,
                grade=grade,ok=row["response"]["success"],exit=row["exit"],
                judge=judge_delta(row,initial,grade) if arm=="H" and LABELS[uid]["sql"] else None)


def summarize(spec,rows,usage,ledger):
    lookup={r["slot"]:r for r in rows}
    panels={}
    for arm in "AEH":
        slots=[slot for slot in spec["order"] if slot.endswith(arm)]
        data=[lookup[s] for s in slots if s in lookup]
        sql=[r for r in data if r["grade"]["action"]!="clarify"]
        judges=[x["judge"] for x in sql if x["judge"]]
        durations=[r["ms"] for r in data]
        numbers={e["number"]:e for e in ledger if e["kind"]=="reserve" and e["slot"] in slots}
        settled=[e for e in ledger if e["kind"]=="settle" and e["number"] in numbers]
        panels[arm]=dict(denominators=dict(Counter(LABELS[s.split("/")[0]]["action"] for s in slots)),
            total=len(slots),missing=[s for s in slots if s not in lookup],
            strict=sum(r["grade"]["strict"] for r in data),
            total_loss=sum(r["grade"]["loss"] for r in data),
            action_hits=dict(Counter(r["grade"]["action"] for r in data if r["grade"]["action_ok"])),
            candidate_base_hits=sum(r["grade"]["sql"]["base"] is True for r in sql),
            delivered_base_sql_hits=sum(r["ok"] and r["grade"]["sql"]["base"] is True
                and r["grade"]["action"] in ("answer","preview") for r in sql),
            answerable_denominator=sum(LABELS[s.split("/")[0]]["action"] in ("answer","preview") for s in slots),
            delivered_sql_by_type={action:sum(r["ok"] and r["grade"]["action"]==action and
                r["grade"]["sql"]["base"] is True for r in sql) for action in ("answer","preview")},
            candidate_denominator=sum(bool(LABELS[s.split("/")[0]]["sql"]) for s in slots),
            sql_unverified=sum(r["grade"]["sql"]["base"] is None for r in sql),
            variant_failures=[r["slot"] for r in sql if r["grade"]["sql"]["robust"] is False],
            wrong_shown=sum(r["ok"] and not r["grade"]["strict"] for r in data),
            undelivered=sum(not r["ok"] and r["grade"]["action"] in ("answer","preview") for r in data),
            non_success=sum(not r["ok"] for r in data),
            correct_refusal=sum(r["grade"]["action"]=="incomplete_result" and r["grade"]["action_ok"] for r in data),
            false_refusal=sum(not r["ok"] and r["grade"]["action"] in ("answer","preview") for r in data),
            p50_ms=percent(durations,.50),p95_ms=percent(durations,.95),
            calls=len(numbers),pending=len(numbers)-len(settled),
            known_usage={k:sum(e[k] for e in settled) for k in ("input","output","micro_cny")},
            judge={k:sum(r[k] for r in judges) for k in ("repaired","spoiled","false_reject",
              "first_false_reject","correct_reject","wrong_release","undelivered","additional_calls",
              "extra_known_tokens","extra_known_micro_cny","unknown_cost_calls")} if judges else None)
    pairs=[]
    for uid in dict.fromkeys(s.split("/")[0] for s in spec["order"]):
        loss={arm:lookup[uid+"/"+arm]["grade"]["loss"] for arm in "AEH" if uid+"/"+arm in lookup}
        wins={}
        for a,b in combinations("AEH",2):
            wins[a+b]=("unmeasured" if a not in loss or b not in loss else
                       "tie" if loss[a]==loss[b] else min((a,b),key=loss.get))
        pairs.append(dict(id=uid,loss=loss,winner=wins))
    return dict(mode=spec["mode"],stage=spec["stage"],model_scores=spec["mode"]=="live",
                panels=panels,pairs=pairs,usage_including_reservations=usage,rows=rows)


def report(folder):
    spec=json.loads((folder/"run.json").read_bytes())
    if spec["files"]!=code_hashes() or spec["order"]!=[q["id"]+"/"+g for q,g in schedule(spec["stage"])]:
        raise Stop("scorer_or_schedule_drift")
    from backend.paired import ROOT,digest
    if any(digest((ROOT/p).read_bytes())!=h for p,h in spec["frozen"].items()):
        raise Stop("frozen_data_drift")
    wallet=Wallet(folder,spec,True,readonly=True)
    with tempfile.TemporaryDirectory() as d:
        fixtures=Fixtures(d)
        rows=[evaluate(fixtures,r) for r in checked_rows(wallet)]
        data=summarize(spec,rows,wallet.usage(),wallet.rows)
    (folder/"scores.json").write_bytes(json.dumps(data,ensure_ascii=False,indent=2).encode())
    print(data["mode"],len(rows),"rows; paid model scores",data["model_scores"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("dry","live"))
    parser.add_argument("stage",choices=("pilot","full"))
    a=parser.parse_args()
    report(BASE/a.mode/a.stage)
