"""Read-only reconstruction of resume numbers from paired DashScope traces (stdlib)."""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
P=Path(__file__).resolve().parents[1]
def read(p):
    return json.loads(p.read_bytes())
def lines(p):
    return list(map(json.loads,p.read_bytes().splitlines()))
def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def compute():
    cases={r["id"]:r for r in lines(P/"evaluation/data/cases.jsonl") if r["split"]=="test"}
    assert len(cases)==60
    mapping=read(P/"archive/baseline-map.json")
    keys=set()
    summary={g:Counter() for g in "ADEFH"}
    covered={g:set() for g in summary}
    matched={g:set() for g in summary}
    multihop={uid for uid,q in cases.items() if len(set(q["tables"]))>=3}
    for b in ("core_01","bfs_01"):
        d=P/"evidence/dashscope"/b
        run=read(d/"run.json")
        assert run["db"]==sha(P/"data/chinook.db")
        assert run["model"]=="deepseek-v4-pro" and run["provider"]=="dashscope" and run["temperature"]==0
        assert run["target"]["stream"] is run["target"]["enable_thinking"] is False
        assert len(run["sources"])==len(mapping)==40
        for key,hash_ in run["sources"].items():
            assert sha(P/mapping[key])==hash_,key
        for raw,score in zip(lines(d/"raw.jsonl"),lines(d/"scores.jsonl"),strict=True):
            g,uid=raw["group"],raw["id"]
            assert g in run["groups"] and raw["version"]==run["version"]
            assert (g,uid)==(score["group"],score["id"]) and (g,uid) not in keys
            keys.add((g,uid))
            required=set(cases[uid]["tables"])
            supplied=set(raw["schemas"][0]["tables"])
            if required<=supplied:
                covered[g].add(uid)
            assert score["all_tables"]==(required<=supplied)
            if score["final"]: matched[g].add(uid)
            if g in "ADE":
                assert len(raw["calls"])==1 and raw["calls"][0]["role"]=="coder"
            s=summary[g]
            s.update(n=1,delivered=int(raw["success"]),tables=len(supplied),
                     calls=len(raw["calls"]),wrong=int(raw["success"] and not score["final"]))
            for c in raw["calls"]:
                for k in ("input_tokens","output_tokens"):
                    x=c.get(k)
                    if x is None:
                        s["unknown_"+k]+=1
                        assert g=="H"
                    else:
                        assert isinstance(x,int) and x>=0
                        s[k]+=x
    assert len(keys)==300 and len(multihop)==36
    for g,s in summary.items():
        s.update(known_tokens=s["input_tokens"]+s["output_tokens"],matched=len(matched[g]),
                 covered=len(covered[g]),covered3=len(multihop & covered[g]))
    a,d,e,h=[summary[g] for g in "ADEH"]
    assert (a['known_tokens'],d['known_tokens'])==(120706,80809)
    assert (d['covered3'],e['covered3'])==(24,34)
    assert (h['matched'],h['wrong'],h['n']-h['delivered'])==(53,3,4)
    diff=a["known_tokens"]-d["known_tokens"]
    new=covered["E"]-covered["D"]
    return dict(groups=summary,baseline_version=run["version"],token_reduction=diff,
      reduction_pct=100*diff/a["known_tokens"],three_plus=len(multihop),
      added=sorted(new),lost=sorted(covered["D"]-covered["E"]),
      matches_on_new={g:len(matched[g]&new) for g in "DE"},
      gained_results=sorted(matched["E"]-matched["D"]),lost_results=sorted(matched["D"]-matched["E"]),
      coverage_delta_pp=100*(e['covered3']-d['covered3'])/len(multihop),h_pct=100*h["matched"]/h["n"],
      h_missed=sorted(set(cases)-matched["H"]))

if __name__=="__main__":
    if not __debug__: raise SystemExit("Do not use -O")
    result=compute()
    stored=P/"acceptance/metrics.json"
    if stored.exists():assert read(stored)==result
    print(json.dumps(result,ensure_ascii=False,indent=2))
