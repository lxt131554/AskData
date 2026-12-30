"""Two post-hoc, in-memory boundary probes. They never enter the benchmark score."""
from contextlib import closing
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.cloud_counter import (inputs, jsonl, require, candidate, fixture, write_json, ROOT,
                                       DB, CLOUD, PRIMARY, SECONDARY, SECOND_PYTHON)

OUT=ROOT/"evidence/cloud_review/edges"
PROBES={
    "T003": ["UPDATE Track SET Composer='known' WHERE Composer IS NULL",
             "UPDATE Track SET Composer=NULL, Milliseconds=172003 WHERE TrackId=1",
             "UPDATE Track SET Composer=NULL, Milliseconds=340347 WHERE TrackId=2"],
    "T010": ["UPDATE Invoice SET BillingState=NULL WHERE InvoiceId IN "
             "(SELECT InvoiceId FROM Invoice WHERE BillingCountry='USA' AND BillingState<>'CA' "
             "ORDER BY InvoiceId LIMIT 10)"]}


def check(payload):
    cases=inputs()
    results={}
    with closing(sqlite3.connect((ROOT/DB).as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        require(any(col[1]=="BillingState" and not col[3] for col in db.execute("PRAGMA table_info(Invoice)")),
                "BillingState cannot be NULL")
        for uid,operations in PROBES.items():
            q=cases[uid]
            with fixture(db,operations) as copy:
                target=[list(row) for row in copy.execute(q["sql"])]
                if uid=="T003":
                    sample=[ms for ms, in copy.execute("SELECT Milliseconds FROM Track WHERE Composer IS NULL ORDER BY TrackId")]
                    exact=Decimal(sum(sample))/(len(sample)*1000)
                    oracle=exact.quantize(Decimal("0.01"),rounding=ROUND_HALF_UP)
                    require(sample==[172003,340347] and target==[[float(oracle)]],"duration control")
                    facts=dict(ms=sample,exact=str(exact),decimal_half_up=str(oracle),
                        before_rounding=list(copy.execute("SELECT AVG(Milliseconds)/1000.0, AVG(Milliseconds/1000.0) "
                                                         "FROM Track WHERE Composer IS NULL").fetchone()))
                else:
                    sample=[i for i, in copy.execute("SELECT InvoiceId FROM Invoice WHERE BillingCountry='USA' "
                                                    "AND BillingState IS NULL ORDER BY InvoiceId")]
                    require(len(sample)==10 and target==[["CA",13.86]],"state control")
                    facts=dict(null_states=sample)
                runs={g:candidate(copy,{"sql":sql,"truncated":False},q,target,set(payload["allowed"]))
                      for g,sql in payload["sql"][uid].items()}
                require(len(runs)==5 and all(r["matched"] is not None for r in runs.values()),"incomplete probe")
                results[uid]=dict(controls=facts,reference=target,reference_sql=q["sql"],results=runs)
    return dict(engine=sqlite3.sqlite_version,tests=results)


def run():
    from backend.sql.policy import _FUNCTIONS
    sql={u:{} for u in PROBES}
    for folder in ["core_01","bfs_01"]:
        scores=jsonl(CLOUD/folder/"scores.jsonl")
        for row in scores:
            if row["id"] in sql:
                require(row["final"] and row["accepted_executed"],"not an archived match")
                sql[row["id"]][row["group"]]=row["sql"]
    payload=dict(allowed=sorted(_FUNCTIONS),sql=sql)
    a=check(payload)
    b=json.loads(subprocess.check_output([str(SECOND_PYTHON),"-B",str(Path(__file__)),"--worker"],
                                         input=json.dumps(payload).encode()))
    require([a["engine"],b["engine"]]==[PRIMARY,SECONDARY],"engine mismatch")
    OUT.mkdir(exist_ok=True,parents=True)
    write_json(OUT/"checks.json",dict(sql=sql,changes=PROBES,results=[a,b]))
    text=["# 两个额外的边界测试","",
          "看过错误后设计的诊断，不计入原库或三批反例成绩。每个变体从只读原库独立复制到内存，"
          "检查外键后切回只读，运行原始候选与参考 SQL。未修改题目或原始数据。","",
          "|题号|SQLite|参考行|A|D|E|F|H|","|---|---|---|---|---|---|---|---|"]
    for uid in PROBES:
        for engine in (a,b):
            tests=engine["tests"][uid]
            values="|".join(str(tests["results"][g]["rows"]) for g in "ADEFH")
            text.append(f"|{uid}|{engine['engine']}|{tests['reference']}|{values}|")
    text+=["","**T003**　只留下两条无作曲者的曲目，时长 172003 和 340347 毫秒。精确平均 256.175 秒，"
           "用十进制四舍五入得 256.18。F/H 逐行换秒再平均，浮点计算在舍入前略低于边界。"
           "原有曲库变体没有专门构造这个临界点。这里建议先聚合整数再统一换算，关键金额使用整数分或 Decimal 复核。","",
           "**T010**　将十张非加州美国发票的州设为空，列允许 NULL。现有 AZ 数量变体没有验证这个分组。"
           "五组都让未知州形成满十张的组，参考 SQL 要求排除未知州。若业务希望单列未知值，应先明确这一口径。","",
           "[两版返回行、十进制复算、SQL 和变体操作](checks.json)"]
    (OUT/"README.md").write_text("\n".join(text)+"\n",encoding="utf8")
    print("\n".join(text[6:10]))


if __name__=="__main__":
    if sys.argv[1:]==["--worker"]:
        print(json.dumps(check(json.load(sys.stdin.buffer))))
    else:
        run()
