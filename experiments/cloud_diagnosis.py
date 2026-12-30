"""Join all 300 scored traces to reviewed explanations, with a separate H text audit."""
from collections import Counter
from hashlib import sha256
import json
from sqlglot import parse_one, exp
from evaluation.common import cases
from evaluation.data.build import require
from phase2.bench import rows
from phase2.compare import save
from phase2.prepare import ROOT

CLOUD=ROOT/"evidence/dashscope"
OUT=ROOT/"evidence/cloud_review"
# These notes are specific to this release. Never import them from the inference path.
WHY={
    ("DE","T001"):"未把最早和最晚发票时间转成 YYYY-MM-DD。",
    ("H","T006"):"三条候选均匹配。校验器以销量 2 太小为由反复退回，最终无交付。",
    ("D","T012"):"已有 Track 却按 Album.Title 统计专辑，偏离曲名频次。",
    ("DE","T022"):"返回了专辑标题，题目要求明细对应的曲名。",
    ("FH","T022"):"把只用于排序的明细 ID 加入输出，四列对三列。",
    ("DE","T029"):"最早日期含时间分量，未遵守日期格式。",
    ("A","T034"):"定义了 mt1、mt2，却引用 mt.Name。别名无效，执行失败。",
    ("H","T034"):"首条按专辑分组漏一行。第二条已匹配，因不足五行等质疑仍被退回。第三条按专辑限量，变体失配。",
    ("A","T041"):"INTERSECT 后的 ORDER BY Name 无法解析为结果列。H 的同类报错改为 ORDER BY 1 后执行成功。",
    ("ADEFH","T042"):"过滤值 UK 与库中 United Kingdom 不一致，计数 0 对 3。",
    ("FH","T045"):"首图缺 Invoice 和 InvoiceLine，规划引用未提供字段，被计划校验拒绝。",
    ("F","T047"):"首图没有艺术家及交易明细等表，首轮计划引用图外字段。",
    ("H","T047"):"旧进程中断。续跑首轮计划超出字段范围，次轮计划仅引用现有字段，生成 SQL 时连接失败，未产出候选。",
    ("D","T054"):"缺 InvoiceLine，生成的同列自等谓词没有把发票关联到歌曲。",
    ("F","T054"):"MAX 返回原始时间戳，缺少要求的日期格式化。",
    ("H","T054"):"首条输出时间戳。校验器把 with sales 理解成要额外展示销售额，重写后日期正确但增加第四列。",
    ("F","T055"):"生成文本中出现重复 GROUP BY，策略层停止，没有送入数据库。",
    ("FH","T019"):"闭区间终点是日期字符串，漏掉 6 月 30 日晚的交易。sales 变体为 8 对 24。",
    ("ADE","T048"):"以 12 月 31 日日期字符串作闭区间终点，遗漏当天中午交易。sales 变体首名为 41.18 对 48.90。",
    ("FH","T053"):"用发票账单国家替代客户居住国。sales 变体首行毫秒数为 50,139,634 对 53,790,893。",
}
NOTES={
    "T010":("补充释义","CA 扩写为 California，代码和金额无误，扩写来自常识。"),
    "T014":("币种未证实","补充了 $ 符号。返回列没有币种。国家表示居住地。"),
    "T048":("币种未证实","金额与行一致，$ 符号缺少列证据。"),
    "T059":("币种未证实","金额与行一致，$ 符号缺少列证据。"),
    "T060":("归因过度","将所服务客户的购买量说成支持人员本人卖出的数量。连接只能证明分配关系。"),
}


def inspect():
    rendering=OUT/"fixed/rendering.jsonl"
    require(sha256(rendering.read_bytes()).hexdigest()=="6f961c982401e85dea7951d23450a85921c83863746ad8953f7c14ebee1ae213",
            "H text or data changed. Re-review before using notes.")
    render={r["id"]:r for r in rows(rendering)}
    references={q["id"]:q for q in cases("test")}
    checks={(r["id"],r["group"]):r for r in rows(OUT/"counter/questions.jsonl")}
    articles=[]
    answers=[]
    for batch in ("core_01","bfs_01"):
        scores={(r["id"],r["group"]):r for r in rows(CLOUD/batch/"scores.jsonl")}
        for line,r in enumerate(rows(CLOUD/batch/"raw.jsonl"),1):
            uid,g=r["id"],r["group"]
            s=scores[uid,g]
            status=checks[uid,g]["final_status"]
            note=next((v for (groups,t),v in WHY.items() if t==uid and g in groups),None)
            require((note is None)==(status=="survived"), (uid,g,status,"missing or stale diagnosis"))
            outside=None
            if s["accepted"]:
                tree=parse_one(s["sql"],read="sqlite")
                ctes={c.alias.casefold() for c in tree.find_all(exp.CTE)}
                given={name.casefold() for name in r["schemas"][0]["tables"]}
                outside=sorted({n.name.casefold() for n in tree.find_all(exp.Table)}-ctes-given)
            a=dict(id=uid,group=g,source=batch,line=line,question=references[uid]["question"],
                   first=s["first"],final=s["final"],accepted=s["accepted"],exit=s["exit"],
                   checked=status,issue=note,unshown_table_names=outside,
                   sql=[x["sql"] for x in r["attempts"]],reference_sql=references[uid]["sql"],
                   calls=[c["global_number"] for c in r["calls"]])
            articles.append(a)
            if g!="H":
                continue
            if uid not in render:
                require(not s["accepted"],"missing summary")
                answers.append(dict(id=uid,status="未交付",reason=note))
                continue
            h=render[uid]
            require(h["historical_summary"]==r["calls"][-1]["content"] and h["matched"]==s["final"]
                    and h["faithful"] and h["mode"]=="inline","render drift")
            category,comment=NOTES.get(uid,("未见新增偏差","未发现与返回行冲突的数值、ID、顺序或额外实质断言。"))
            answers.append(dict(id=uid,status=category,comment=comment,sql_diagnosis=note,
                                original_match=s["final"],checked=status,question=a["question"],
                                columns=h["columns"],rows=h["rows"],answer=h["historical_summary"]))
    require(len(answers)==60 and len(articles)==300,"incomplete")
    for name,items in (("diagnosis",articles),("answers",answers)):
        (OUT/(name+".jsonl")).write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in items),encoding="utf8")
    facts={"text":dict(Counter(a["status"] for a in answers)),"groups":{}}
    for g in "ADEFH":
        facts["groups"][g]={}
        for key,criterion in (("accepted",lambda r:r["accepted"]),("matched",lambda r:r["final"]),
                              ("survived",lambda r:r["checked"]=="survived")):
            data=[r for r in articles if r["group"]==g and criterion(r)]
            facts["groups"][g][key]=dict(n=len(data),outside=[r["id"] for r in data if r["unshown_table_names"]])
    save(OUT/"diagnosis.json",facts)
    print(facts)


if __name__=="__main__":
    inspect()
