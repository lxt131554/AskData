import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import httpx
import pytest
from v21.batch import prepare,process,BASE,mock_session,check_pilot
from v21.wallet import Wallet,Stop
from v21.transport import Adapter,MODEL
from v21.search import PairedService
from v21.batch import config


def test_chinese_and_mismatch(tmp_path):
    spec,cats=prepare("pilot","dry")
    with httpx.Client(trust_env=False) as session,pytest.raises(Stop,match="mock_required"):
        process(tmp_path,spec,cats,session)
    with mock_session() as session,pytest.raises(Stop,match="unapproved_session"):
        process(tmp_path,{**spec,"mode":"live"},cats,session)
    with mock_session() as session:
        data=process(tmp_path,spec,cats,session)
    assert data["pilot_valid"] and data["paid_dispatches"]==0
    with pytest.raises(Stop,match="incompatible"):
        check_pilot(tmp_path,{**spec,"mode":"live"})
    with pytest.raises(Stop,match="incompatible"):
        check_pilot(tmp_path,{**spec,"source_sha":"new"})


def test_high_tier_is_stopped_before_wire(tmp_path):
    spec,cats=prepare("pilot","dry")
    w=Wallet(tmp_path,spec,False)
    with mock_session() as session:
        adapter=Adapter(session,w,"sales-01/A")
        out=PairedService(cats["sales"],config("sales","A"),adapter)("测"*1950)
        assert out["exit_reason"]=="input_or_output_tier"
        assert not w.usage()["calls"] and not adapter.calls


def test_record_attempts_on_budget_stop(tmp_path):
    spec,cats=prepare("pilot","dry")
    w=Wallet(tmp_path,spec,False)
    n=[0]
    def send(req):
        n[0]+=1
        if n[0]==1:
            raise httpx.ConnectError("simulated")
        return httpx.Response(200,json=dict(model=MODEL,id="fake",usage=dict(
            prompt_tokens=77,completion_tokens=9,total_tokens=86),choices=[dict(finish_reason="stop",
            message=dict(content="SELECT missing"+str(n[0])+" FROM Orders"))]))
    with httpx.Client(transport=httpx.MockTransport(send)) as session:
        adapter=Adapter(session,w,"sales-01/A")
        out=PairedService(cats["sales"],config("sales","A"),adapter)("订单")
        assert out["exit_reason"]=="call_budget"
        assert n[0]==3 and w.usage()["pending"]==[1]
        assert len(out["trace"][-1]["candidates"])==2
