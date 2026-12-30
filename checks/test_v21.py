import json
from concurrent.futures import ThreadPoolExecutor
import sys
import httpx
import pytest
from v21.wallet import Wallet,Stop,caps,cost,exclusive
from v21.batch import prepare,process,check_pilot,questions,schedule,config,BASE
from v21.transport import mock_session,live_session,Adapter,MODEL,URL
from v21.search import PairedService
from v21.grading import diagnostics,NEG,Fixtures,LABELS,CHANGES
from v21.report import judge_delta


@pytest.fixture(scope="module")
def setup():
    return prepare("pilot","dry")


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return Fixtures(tmp_path_factory.mktemp("grading"))


@pytest.mark.parametrize("uid",list(NEG))
def test_counterexamples(db,uid):
    case=NEG[uid]
    first=db.candidate(uid,case["wrong"])
    assert first["base"] is True and first["robust"] is False
    assert all(first["variants"][v]["match"] for v in CHANGES[uid.split("-")[0]])
    for sql in (case["equivalent"],LABELS[uid]["sql"]):
        result=db.candidate(uid,sql)
        assert result["base"] and result["robust"]


def test_reject_not_sql(db):
    r=dict(success=False,exit_reason="incomplete_result",rows=[])
    g=db.grade("stock-09",r,"SELECT delta FROM Moves ORDER BY id")
    assert g["action_ok"] and g["sql"]["base"] is False and not g["strict"]
    assert db.grade("stock-09",r,None)["sql"]["base"] is None
    assert db.grade("stock-09",r,LABELS["stock-09"]["sql"])["strict"]
    assert db.grade("sales-19",dict(success=False,exit_reason="clarify"),None)["sql"]["base"] is None


def test_empty_and_preview(db):
    assert not db.compare("stock-07","SELECT qty AS id FROM Bins WHERE qty>100","base")["shape"]
    uid="stock-10"
    sql=LABELS[uid]["sql"]
    data=dict(success=True,exit_reason="success",sql=sql,truncated=True,row_count=100,
              columns=["id"],rows=[[i] for i in range(1,101)],analysis="预览",warnings=["partial_preview"])
    assert db.grade(uid,data,sql)["strict"]
    for changes in [dict(analysis="完整"),dict(warnings=[]),dict(truncated=False),dict(columns=["delta"]),
                    dict(rows=data["rows"][::-1]),dict(rows=data["rows"][:99])]:
        assert not db.grade(uid,{**data,**changes},sql)["strict"]
    assert db.compare(uid,"SELECT phone FROM People","base")["match"] is None


def test_diagnostics():
    d=diagnostics()
    assert len(d["changed"])==34 and d["crosschecks"]==355 and d["scored_checks"]==340


def test_ledger_equivalence(db):
    sql=("SELECT b.id,coalesce(sum(h.qty),0) FROM Bins b LEFT JOIN Holds h "
         "ON b.id=h.bin_id GROUP BY b.id ORDER BY b.id")
    r=db.candidate("stock-15",sql)
    assert r["variants"]["supply"]["match"] is False and r["variants"]["supply"]["diagnostic_only"]
    assert r["variants"]["supply_balanced"]["match"] is True and r["robust"]


def test_critical_table_evidence(setup):
    from v21.search import search
    _,cats=setup
    for domain,q,table in [("sales","退单的交易单","Refunds"),("stock","库存异动","Moves")]:
        event={}
        c=cats[domain]
        search(c,q,0,event)
        assert table in event["tables"] and event["vector"] and event["keyword"]
        assert "内部" not in str(event)
    assert "退款" in " ".join(cats["sales"].index._details.values())
    assert all("private_note" not in f["rerank_text"] for f in cats["sales"].fields)


def test_no_live_or_unknown_input(monkeypatch):
    monkeypatch.setattr(httpx.Client,"send",lambda *a,**kw:pytest.fail("live request"))
    with pytest.raises(Stop):
        with live_session("pilot","old"):
            pytest.fail("unlocked")
    import v21.batch as batch
    monkeypatch.setattr(sys,"argv",["batch","pilot","--live"])
    with pytest.raises(Stop,match="new_approval"):
        batch.main()
    assert [q["id"] for q in questions("pilot")]==["sales-01","stock-02"]
    assert len(schedule("full"))==108
    assert "".join(a for q,a in schedule("full")[:9])=="AEHEHAHAE"
    with pytest.raises(ValueError):
        config("../other.db","E")
    monkeypatch.setitem(batch.HASHES,"sales","tampered")
    with pytest.raises(Stop):
        questions("pilot")


def test_caps_and_precharge(tmp_path):
    for stage,count in [("pilot",28),("full",476)]:
        limit=caps(stage)
        assert limit["calls"]==count and limit["micro_cny"]==count*cost(6000,512)
        assert limit["output"]==count*512 and limit["input"]==count*6000
    w=Wallet(tmp_path,dict(limits=caps("pilot")),False)
    with pytest.raises(Stop,match="tier"):
        w.reserve("x/A","coder","太"*2000,384,3)
    assert not w.usage()["calls"]
    for i in range(3):
        num,_=w.reserve("x/A","coder","q",384,3)
        assert w.usage()["pending"]==[num]
        w.settle(num,80,40)
    assert w.usage()["micro_cny"]==3*cost(80,40)
    with pytest.raises(Stop,match="slot"):
        w.reserve("x/A","coder","q",384,3)
    with pytest.raises(Stop,match="invalid_usage"):
        w.settle(num,80,40)


@pytest.mark.parametrize("key",["calls","micro_cny","input","output"])
def test_separate_caps(tmp_path,key):
    limits={**caps("pilot"),key:0}
    w=Wallet(tmp_path,dict(limits=limits),False)
    with pytest.raises(Stop,match="limit_"+key):
        w.reserve("x/A","coder","q",384,1)
    assert not w.usage()["calls"]


def test_batch_timeout_overrun(tmp_path):
    now=[1000]
    spec=dict(limits=caps("pilot"))
    w=Wallet(tmp_path,spec,False,clock=lambda:now[0])
    num,_=w.reserve("s/H","planner","q",512,1)
    now[0]+=900
    with pytest.raises(Stop,match="timeout"):
        w.reserve("s/H","planner","q",512,1)
    with pytest.raises(Stop,match="provider_overrun"):
        w.settle(num,999,20)
    with pytest.raises(Stop,match="reconciliation"):
        Wallet(tmp_path,spec,True)


def test_concurrent_writer(tmp_path):
    def acquire():
        with exclusive(tmp_path):
            pass
    with exclusive(tmp_path),ThreadPoolExecutor(2) as pool:
        futures=[pool.submit(acquire) for _ in range(2)]
        for f in futures:
            with pytest.raises(Stop,match="writer_busy"):
                f.result()
    acquire()


def test_tail_corruption_version_and_duplicate(tmp_path):
    spec=dict(limits=caps("pilot"),version=1)
    w=Wallet(tmp_path,spec,False)
    w.reserve("s/A","coder","x",30,2)
    with pytest.raises(Stop,match="already"):
        Wallet(tmp_path,spec,False)
    with pytest.raises(Stop,match="drift"):
        Wallet(tmp_path,dict(spec,version=2),True)
    p=tmp_path/"journal.jsonl"
    data=p.read_bytes()
    p.write_bytes(data[:-1])
    with pytest.raises(Stop,match="tail"):
        Wallet(tmp_path,spec,True)
    p.write_bytes(data.splitlines(keepends=True)[0])
    with pytest.raises(Stop,match="checkpoint"):
        Wallet(tmp_path,spec,True)
    p.write_bytes(data.replace(b"reserve",b"tamper"))
    with pytest.raises(Stop,match="journal"):
        Wallet(tmp_path,spec,True)


def reply(content="SELECT 1",model=MODEL):
    return httpx.Response(200,json=dict(model=model,id="request",usage=dict(
          prompt_tokens=77,completion_tokens=9,total_tokens=86),choices=[dict(finish_reason="stop",
          message=dict(content=content))]))


@pytest.mark.parametrize("fault",["timeout","connect","empty","bad_json","empty_body","model","retry_429"])
def test_physical_dispatch(tmp_path,setup,fault):
    spec,cats=setup
    w=Wallet(tmp_path,spec,False)
    sent=[]
    def send(req):
        assert req.method=="POST" and str(req.url)==URL and "authorization" not in req.headers
        body=json.loads(req.content)
        assert set(body)=={"messages","enable_thinking","temperature","model","stream","max_tokens"}
        assert body["model"]==MODEL and body["temperature"]==0 and not body["enable_thinking"]
        assert body["stream"] is False and "客户" in body["messages"][0]["content"]
        assert body["max_tokens"]==384 and len(w.usage()["pending"])>0
        sent.append(body)
        if len(sent)==1:
            if fault=="timeout":
                raise httpx.ReadTimeout("timeout")
            if fault=="connect":
                raise httpx.ConnectError("unreachable")
            if fault=="retry_429":
                return httpx.Response(429)
            if fault=="empty":
                return reply("")
            if fault=="empty_body":
                return httpx.Response(200,content=b"")
            if fault=="model":
                return reply(model="different")
            return httpx.Response(200,json={})
        return reply()
    with httpx.Client(transport=httpx.MockTransport(send)) as session:
        adapter=Adapter(session,w,"sales-01/A")
        result=PairedService(cats["sales"],config("sales","A"),adapter)("客户")
    if fault in ("timeout","connect","retry_429"):
        assert result["success"] and len(sent)==2
        assert w.usage()["pending"]==[1] and w.usage()["calls"]==2
    else:
        assert not result["success"] and len(sent)==1
        if fault=="empty":
            assert not w.usage()["pending"]
        if fault=="model":
            assert adapter.failure=="model_or_usage_drift"


def test_crash_resume_no_redispatch(tmp_path,setup):
    spec,cats=setup
    def crash(request):
        raise KeyboardInterrupt
    with httpx.Client(transport=httpx.MockTransport(crash)) as session,pytest.raises(KeyboardInterrupt):
        process(tmp_path,spec,cats,session)
    with mock_session() as session:
        receipt=process(tmp_path,spec,cats,session,True)
    assert receipt["finished"]==6 and receipt["usage"]["slots"]["sales-01/A"]==1
    assert receipt["usage"]["pending"]==[1] and not receipt["pilot_valid"]
    with pytest.raises(Stop,match="already_complete"):
        Wallet(tmp_path,spec,True)
    with pytest.raises(Stop):
        check_pilot(tmp_path,spec)


def test_dry_pilot_and_switch_guard(tmp_path,setup):
    import copy
    spec,cats=setup
    modified=copy.deepcopy(spec)
    modified["effective"]["salesA"]["judge"]=True
    with mock_session() as session,pytest.raises(Stop,match="preflight"):
        process(tmp_path,modified,cats,session)
    assert not any(r["kind"]=="reserve" for r in Wallet(tmp_path,modified,True).rows)


@pytest.mark.parametrize("was,now,delivered,metric",[
    (False,True,True,"repaired"),(True,False,True,"spoiled"),
    (True,None,False,"false_reject"),(False,False,True,"wrong_release")])
def test_judge_accounting(was,now,delivered,metric):
    row=dict(response=dict(success=delivered),calls=[dict(role="coder"),dict(role="validator")],
             trace=[dict(result_checks={"action":"accept"}),dict(decision={"verdict":"fail"})])
    d=judge_delta(row,dict(base=was),dict(sql=dict(base=now)))
    assert d[metric] and d["additional_calls"]==1
