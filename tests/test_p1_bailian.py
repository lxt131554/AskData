import json
from unittest.mock import patch
import httpx
import pytest
from phase2 import bench, pipeline, bailian
from backend.core import llm
import config


def test_explicit_pin_and_missing_key(monkeypatch):
    monkeypatch.setenv("ASKDATA_PROVIDER","dashscope")
    monkeypatch.delenv("ASKDATA_LOCAL_MODEL",raising=False)
    monkeypatch.setenv("ASKDATA_CODER_FALLBACK","deepseek:other")
    monkeypatch.setitem(config.PROVIDERS["dashscope"],"api_key",None)
    with pytest.raises(RuntimeError,match="DASHSCOPE"):
        llm.get_llm("coder")
    monkeypatch.setitem(config.PROVIDERS["dashscope"],"api_key","test")
    for role in config.MODEL_ROLES:
        model = llm.get_llm(role)
        assert model.primary == ("dashscope", "deepseek-v4-pro") and model.fallback is None


def test_gate():
    args=bench.args_for(["example","--provider","dashscope","--model",bailian.MODEL,
                         "--groups","A","--limit","2","--max-calls","2"])
    assert bailian.stage(args)=="pilot"
    args.groups, args.limit = "EFH",1
    with pytest.raises(SystemExit,match="Voucher"):
        bailian.stage(args)
    args.voucher_confirmed=True
    assert bailian.stage(args)=="roles"
    args.groups,args.split="AEFH","test"
    assert bailian.stage(args)=="core"


def test_reserve_before_sending_unpriced_and_success(tmp_path):
    folder=tmp_path/"r"
    folder.mkdir()
    w=bailian.Wallet(folder,True,5)
    w.active=("D001","A")
    def use():
        return dict(role="coder",prompt_bytes=4000,limit=320)
    call=use()
    w(call)
    assert bailian.totals(bench.rows(w.ledger))["unknown"]==1
    call.update(input_tokens=1111,output_tokens=45,model=bailian.MODEL,finish="stop")
    w.settle(call)
    assert bailian.totals(bench.rows(w.ledger))["micro_cny"]==1111*12+45*24
    call=use()
    w(call)
    call.update(input_tokens=None,output_tokens=None)
    w.settle(call)
    assert bailian.totals(bench.rows(w.ledger))["unknown"]==1
    with pytest.raises(RuntimeError):
        w(use())


@pytest.mark.parametrize("limit",["PILOT","TOTAL","CALLS","TOKENS"])
def test_cross_batch_no_overspend(tmp_path,monkeypatch,limit):
    monkeypatch.setattr(bailian,limit,{"PILOT":15000,"TOTAL":15000,"CALLS":1,"TOKENS":1300}[limit])
    for name in ("first","second"):
        folder=tmp_path/name
        folder.mkdir()
        w=bailian.Wallet(folder,True,20)
        w.active=("D001","A")
        call=dict(role="coder",prompt_bytes=50,limit=40)
        if name=="first":
            w(call)
        else:
            with pytest.raises(RuntimeError):
                w(call)
            assert not (folder/"dispatch.jsonl").exists()


def test_dashscope_real_sdk_offline_http(tmp_path,monkeypatch):
    folder=tmp_path/"run"
    folder.mkdir()
    w=bailian.Wallet(folder, True, 2)
    w.active=("D001","A")
    monkeypatch.setitem(config.PROVIDERS["dashscope"],"api_key","unit-test")
    monkeypatch.delenv("ASKDATA_LOCAL_MODEL",raising=False)
    def fake(client,request,**kw):
        assert not client.trust_env and not client.follow_redirects
        assert str(request.url)=="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        assert request.headers["authorization"]=="Bearer unit-test"
        payload=json.loads(request.content)
        assert payload["enable_thinking"] is False and payload["temperature"]==0
        assert payload["max_tokens"]==320 and payload["model"]==bailian.MODEL
        assert "max_completion_tokens" not in payload
        assert len(bench.rows(w.ledger))==1
        return httpx.Response(200,request=request,json={
            "id":"chatcmpl-test","model":bailian.MODEL,"object":"chat.completion","created":1,
            "choices":[{"index":0,"finish_reason":"stop","message":{
                "role":"assistant","content":"SELECT COUNT(*) FROM Track"}}],
            "usage":{"prompt_tokens":1111,"completion_tokens":45,"total_tokens":1156,
                     "prompt_tokens_details":{"cached_tokens":44}}})
    llm._build_client.cache_clear()
    with patch.object(httpx.Client,"send",fake):
        row=pipeline.Request(("dashscope",bailian.MODEL),"A",None,w).measure("How many tracks?")
    llm._build_client.cache_clear()
    assert row["success"] and w.stop is None, row
    assert row["calls"][0]["cached_tokens"]==44
    assert row["calls"][0]["micro_cny"]==bailian.cost(1111,45)
    assert "unit-test" not in json.dumps(row)
