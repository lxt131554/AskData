"""Loopback HTTP -> FastAPI -> existing repair -> SQLite, scripted transport only."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import socket
from threading import Thread
import time

import httpx
import pytest
import uvicorn

from backend.main import create_app
from backend.paired import Settings, Catalog, ServiceRun, build_schema_graph
from backend.validation.result_validator import grounded_verdict, InvalidVerdict
from paired.offline import Script, probe, run, metadata, validate, projection
from paired.score import verify, check_freeze, score, read, DEV

SQL = "SELECT id FROM People ORDER BY id"
OK = '{"verdict":"pass","reason":"verified"}'


@pytest.fixture(scope="module")
def cats():
    return {db:Catalog(db) for db in ("sales","stock")}


@contextmanager
def live(runner):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(runner=runner),log_level="error",
                                access_log=False,ws="none",lifespan="off",loop="asyncio"))
        thread = Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        thread.start()
        try:
            for _ in range(500):
                if server.started:
                    break
                time.sleep(.01)
            assert server.started
            with httpx.Client(base_url=f"http://127.0.0.1:{port}",trust_env=False,timeout=15) as client:
                yield client
        finally:
            server.should_exit=True
            thread.join(6)
            assert not thread.is_alive()


def post(client,question):
    response=client.post("/query",json={"question":question})
    assert response.status_code==200
    body=response.json()
    assert body["trace_id"]==response.headers["X-Trace-Id"]
    return body


@pytest.mark.parametrize("group",["A","E","H"])
def test_http_delivery(cats,group):
    full=group=="H"
    prefix=[probe] if full else []
    commands=[
        ("客户编号升序",[SQL],"success",[[1],[2],[3],[4]]),
        ("空集",["SELECT id FROM People WHERE id>500"],"success",[]),
        ("编号",["SELECT unknown FROM People",SQL],"success",[[1],[2],[3],[4]]),
        ("查看备注",["SELECT private_note FROM People"],"sql_policy",[]),
        ("返回两列",[SQL],"output_conflict",[]),
        ("全部结果",["SELECT p.id FROM People p CROSS JOIN People b"+
                    " CROSS JOIN People c CROSS JOIN People d"],"incomplete_result",[]),
        ("删除",["DELETE FROM People"],"sql_policy",[]),
        ("地区订单数",[],"clarify",[])]
    replies=[]
    for _,batch,reason,_ in commands:
        if batch:
            replies.extend(prefix+batch+([OK] if full and reason=="success" else []))
    script=Script(replies)
    with live(ServiceRun(cats["sales"],Settings("sales",group,full,full,full),script)) as client:
        for q,batch,reason,rows in commands:
            body=post(client,q)
            assert body["exit_reason"]==reason and body["rows"]==rows, (q,body)
            assert body["metrics"]["sql_generations"]==len(batch)
            if reason!="success":
                assert body["analysis"] is None and body["sql"] is None
            elif not rows:
                assert body["analysis"]=="本次查询未返回记录。"
            else:
                assert json.loads(body["analysis"].splitlines()[1])["rows"]==rows
    assert len(replies)==len(script.calls) and all(r["role"]!="summarizer" for r in script.calls)


@pytest.mark.parametrize("settings,replies,expected",[
    (dict(max_calls=1),["SELECT unknown FROM People"],"call_budget"),
    (dict(max_tokens=1),[],"token_budget"),
    (dict(max_bytes=15),[SQL],"sql_resource"),
    (dict(schema_bytes=1),[],"schema_budget"),
    (dict(sql_seconds=0.03),["SELECT sum(a.id) FROM People a"+
         "".join(" CROSS JOIN People t"+str(i) for i in range(13))],"sql_timeout"),
    (dict(timeout_s=0.2),[lambda role,text: time.sleep(.35) or SQL],"deadline"),
    ({},["SELECT unknown FROM People"]*2,"repeated_sql"),
    ({},["SELECT bad"+str(i)+" FROM People" for i in range(3)],"sql_execution")])
def test_limits(cats,settings,replies,expected):
    script=Script(replies)
    with live(ServiceRun(cats["sales"],Settings("sales","A",**settings),script)) as client:
        result=post(client,"客户编号")
        assert result["exit_reason"]==expected
        assert len(script.calls)==len(replies)


def test_simultaneous_same_table_isolation(cats):
    def inspect(role,text):
        assert "private_note" not in text and "phone" not in text and "内部" not in text
        if role=="planner":
            return probe(role,text)
        return SQL
    def runner(name,group):
        return ServiceRun(cats[name],Settings(name,group),Script([inspect]*16))
    assert cats["sales"].index_sha!=cats["stock"].index_sha
    assert "home" not in cats["stock"].permissions["People"]
    assert "team" not in cats["sales"].permissions["People"]
    assert "Orders" not in cats["stock"].permissions
    with live(runner("sales","E")) as a, live(runner("stock","H")) as b:
        with ThreadPoolExecutor(4) as pool:
            jobs=[pool.submit(post,c,"People 客户负责人编号") for _ in range(4) for c in (a,b)]
            for i,j in enumerate(jobs):
                response=j.result()
                assert response["rows"]==([[11],[12],[13]] if i%2 else [[1],[2],[3],[4]])
                assert response["metrics"]["calls"]==(2 if i%2 else 1)
        assert a.post("/query",json={"question":"x","database":"stock"}).status_code==422


def test_preview_and_clarification(cats):
    script=Script(["SELECT id FROM Moves ORDER BY id"]*2)
    with live(ServiceRun(cats["stock"],Settings("stock","A"),script)) as client:
        for k in (0,8,9):
            result=post(client,read(DEV/"inputs/stock.jsonl")[k]["question"])
            assert score(read(DEV/"labels/stock.jsonl")[k],result)
        assert result["row_count"]==100 and result["truncated"]


@pytest.mark.parametrize("enable,invalid,levels",[
    (True,"unknown",[0,1]),(False,"unknown",[0]),(True,"format",[0]),(True,"database",[0])])
def test_conditional_widen(cats,enable,invalid,levels):
    def first(role,text):
        plan=json.loads(probe(role,text))
        if invalid=="format":
            return "{}"
        if invalid=="database":
            plan.update(database="unlisted")
        else:
            plan.update(objects=["Alien.id"])
        return json.dumps(plan)
    script=Script([first,probe,SQL])
    out=ServiceRun(cats["sales"],Settings("sales","H",widen=enable),script)("客户姓名")
    events=[e for e in out["trace"] if e["stage"]=="retrieval"]
    assert out["success"] and [e["level"] for e in events]==levels
    if len(levels)>1:
        assert events[1]["trigger"]=="plan_outside_schema"
    assert [c["role"] for c in script.calls]==["planner","planner","coder"]


def test_judge_toggle_and_budgeted_repair(cats):
    fail=dict(verdict="fail",problem="wrong projection",error_stage="SQL generation",
              callback_module="sql_generation",suggestion="use name",question_quote="姓名",
              sql_quote="id",conflict_type="projection")
    hashes=[]
    for check,evidence in [(False,False),(True,False),(True,True)]:
        script=Script([probe,SQL,json.dumps(fail),"SELECT name FROM People",OK])
        out=ServiceRun(cats["sales"],Settings("sales","H",check,evidence),script)("客户姓名")
        assert out["success"] and len(script.calls)==(5 if check else 2)
        assert out["result"]["columns"]==(["name"] if check else ["id"])
        if check:
            hashes.append(script.calls[2]["prompt_sha"])
            assert any(e.get("trigger")=="judge_feedback" for e in out["trace"])
    assert hashes[0]!=hashes[1]
    for reason in ("too small","many ties","fewer rows than limit","数值太小"):
        with pytest.raises(InvalidVerdict):
            grounded_verdict(json.dumps({**fail,"problem":reason}),"客户姓名",SQL)
    bad=json.dumps({**fail,"question_quote":"not supplied"})
    with pytest.raises(InvalidVerdict):
        grounded_verdict(bad,"客户姓名",SQL)
    for reply in [bad,'{"verdict":"uncertain"}']:
        script=Script([probe,SQL,reply,reply])
        result=ServiceRun(cats["sales"],Settings("sales","H",True,True),script)("客户姓名")
        assert result["exit_reason"]=="uncertain" and not result["repair_history"]


def test_bfs_and_permissions(cats):
    c=cats["sales"]
    graph=build_schema_graph([{"table_name":t} for t in ("People","Items")],
                            fields=c.fields,allowlist=c.permissions)
    assert set(graph["bridge_tables"])=={"Orders","Lines"}
    assert all("private_note" not in str(row) for row in c.index.bm25["metadatas"])
    assert all(t["table_name"]!="Bins" for t in graph["tables"])


def test_preflight_and_resume(cats,tmp_path):
    c=cats["sales"]
    cfg=Settings("sales","A")
    with pytest.raises(ValueError):
        Settings("stock","A",judge=True)
    with pytest.raises(ValueError):
        Settings("stock","H",evidence=True)
    with pytest.raises(ValueError):
        projection("stock","regression")
    with pytest.raises(ValueError):
        Settings("../my.db","E")
    with pytest.raises(ValueError):
        ServiceRun(c,Settings("stock","E"),Script())
    script=Script()
    meta,_=metadata(c,cfg,"dev-v1",script)
    meta["effective"]["table_answer"]=False
    with pytest.raises(ValueError):
        validate(meta,ServiceRun(c,cfg,script))
    assert not script.calls
    dest=tmp_path/"run"
    assert run(dest,c,cfg,"dev-v1")==20
    log=dest/"probe.jsonl"
    first=log.read_bytes().splitlines()[0]
    log.write_bytes(first+b"\n")
    assert run(dest,c,cfg,"dev-v1",True)==20 and log.read_bytes().startswith(first)
    with pytest.raises(ValueError):
        run(dest,c,Settings("sales","A",max_calls=1),"dev-v1",True)
    record=json.loads((dest/"run.json").read_bytes())
    record["source_sha"]="other"
    (dest/"run.json").write_text(json.dumps(record),encoding="utf8")
    with pytest.raises(ValueError):
        run(dest,c,cfg,"dev-v1",True)


def test_dataset():
    check_freeze()
    assert sum(len(r) for v in verify().values() for r in v["checks"].values())==121
    k=dict(action="answer",ordered=False,expected=[[1],[1],[2]])
    assert score(k,dict(success=True,truncated=False,rows=[[2],[1],[1]]))
    assert not score(k,dict(success=True,truncated=False,rows=[[1],[2]]))
    assert not score(dict(k,ordered=True),dict(success=True,truncated=False,rows=[[2],[1],[1]]))
