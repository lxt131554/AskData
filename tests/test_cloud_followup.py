"""No paid calls. Exercise actual guards, planner parsing, retrieval fallback and test archive."""
import json
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from langchain_core.runnables import RunnableLambda
from backend.cot import cot_generator as planner
from backend.validation import full_repair as flow, repair_pipeline as repair, result_validator as judge
from backend.cot.schema_graph import build_schema_graph, SchemaBudgetExceeded
from experiments import cloud_billing as billing

HITS = [{"table_name":"Track", "field_name":"Name"}]
MORE = HITS + [{"table_name":"Album", "field_name":"Title"}]
PLAN = dict(database="chinook", objects=["Album.Title"], instruction="list titles", output="titles")


def workflow(monkeypatch, enabled, first, second, wide=MORE):
    monkeypatch.setenv("ASKDATA_PLAN_WIDEN",str(int(enabled)))
    monkeypatch.setenv("ASKDATA_TABLE_ANSWER","1")
    monkeypatch.setenv("ASKDATA_RESULT_CHECKS","1")
    monkeypatch.setenv("ASKDATA_QUESTION_PLAN","0")
    retrieval = Mock(side_effect=[HITS, wide])
    monkeypatch.setattr(flow,"_retrieve",retrieval)
    prompts=[]
    replies=iter((first,second))
    def invoke(q, hits, **kw):
        graph=build_schema_graph(hits)
        prompts.append([t["table_name"] for t in graph["tables"]])
        return planner._parse_cot_output(json.dumps(next(replies)),graph)
    monkeypatch.setattr(flow,"generate_cot",invoke)
    coder=Mock(return_value="SELECT Title FROM Album ORDER BY AlbumId LIMIT 2")
    monkeypatch.setattr(repair,"generate_sql",coder)
    validate=Mock(return_value={"verdict":"pass","reason":"checked"})
    monkeypatch.setattr(flow,"validate_result",validate)
    result=flow.run_with_validation("Show at most two album titles",verbose=False)
    return result, [x.kwargs["level"] for x in retrieval.call_args_list], prompts, coder, validate


def test_widen_reuses_second_planning_slot(monkeypatch):
    out, levels, prompts, coder, validate=workflow(monkeypatch,True,PLAN,PLAN)
    assert levels==[0,1] and len(prompts)==2 and "Album" in prompts[1]
    assert out["success"] and out["rounds_used"]==0 and out["result"]["row_count"]==2
    assert coder.call_args.args[1]==MORE and "Album" in validate.call_args.kwargs["schema_text"]


@pytest.mark.parametrize("enabled,first",[(False,PLAN),(True,{}),(True,dict(PLAN,database="other"))])
def test_no_expansion_for_other_errors(monkeypatch,enabled,first):
    out,levels,prompts,coder,_=workflow(monkeypatch,enabled,first,PLAN)
    assert levels==[0] and len(prompts)==2 and not coder.called and out["exit_reason"]=="invalid_plan"


@pytest.mark.parametrize("wide,reason",[(HITS,"invalid_plan"),([], "no_candidates"),
    (SchemaBudgetExceeded("too wide"),"schema_budget")])
def test_bounded_failure(monkeypatch,wide,reason):
    out,levels,prompts,coder,_=workflow(monkeypatch,True,PLAN,PLAN,wide)
    assert levels==[0,1] and len(prompts)<=2 and not coder.called and out["exit_reason"]==reason


def test_access_policy_still_enforced(monkeypatch):
    monkeypatch.setenv("ASKDATA_SQL_ALLOWLIST",'{"Track":["Name"]}')
    out,levels,prompts,coder,_=workflow(monkeypatch,True,PLAN,PLAN)
    assert levels==[0,1] and "Album" not in prompts[1]
    assert out["exit_reason"]=="invalid_plan" and not coder.called


@pytest.mark.parametrize("enabled",[True, False])
def test_judge_guidance_only_by_opt_in(monkeypatch,enabled):
    monkeypatch.setenv("ASKDATA_JUDGE_EVIDENCE",str(int(enabled)))
    monkeypatch.delenv("ASKDATA_LOCAL_MODEL",raising=False)
    prompts=[]
    def respond(prompt):
        prompts.append(prompt.to_string())
        return SimpleNamespace(content='{"verdict":"fail","error_stage":"SQL generation",'
                            '"problem":"wrong unit","callback_module":"sql_generation","suggestion":"use seconds"}')
    monkeypatch.setattr(judge,"get_llm",lambda role:RunnableLambda(respond))
    result=judge.validate_result("Most active runners", "T", {}, "SELECT 1",
        {"success":True,"error":None,"columns":["time"],"rows":[[2]],"row_count":1})
    assert ("A small or tied value" in prompts[0]) is enabled
    assert ("suspicious unless" in prompts[0]) is not enabled
    assert result["verdict"]=="fail"


def test_archived_interruptions():
    audit, questions, calls = billing.audit()
    assert len(questions)==305 and len(calls)==569
    assert [c["global_number"] for c in calls if not c["usage_known"]]==[396,399,548]
    assert [c["global_number"] for c in calls if c["interrupted"]]==[*range(385,397),548]
    assert audit["response_issues"]==[399] and audit["totals"]["budget_micro_cny"]==11662512
    assert audit["totals"]["estimated_micro_cny"] is None and audit["totals"]["billed_micro_cny"] is None
    assert sum(a["calls"] for a in audit["arms"].values())==556


def test_correct_projection_in_new_manifest(monkeypatch):
    from phase2.bench import args_for,metadata,QUESTION_HASH
    import config
    monkeypatch.setitem(config.PROVIDERS["dashscope"],"api_key","offline-placeholder")
    for k in ("OPENAI_API_BASE","OPENAI_BASE_URL","OPENAI_PROXY"):
        monkeypatch.delenv(k,raising=False)
    for split in ("test","dev"):
        spec, _ = metadata(args_for(("check --provider dashscope --model deepseek-v4-pro "
            "--groups A --max-calls 2 --pilot roles_01 --split "+split).split()))
        assert spec["projection"]==QUESTION_HASH[split]!=spec["sources"]["phase2/bailian.py"]


def test_memory_probes_preserve_database_and_scores():
    from experiments.cloud_edges import OUT, ROOT, DB, check
    from backend.sql.policy import _FUNCTIONS
    from phase2.prepare import digest
    artifact=json.loads((OUT/"checks.json").read_text(encoding="utf8"))
    before=digest(ROOT/DB)
    result=check({"sql":artifact["sql"],"allowed":sorted(_FUNCTIONS)})
    assert before==digest(ROOT/DB)
    t=result["tests"]
    assert t["T003"]["controls"]["decimal_half_up"]=="256.18"
    assert [g for g in "ADEFH" if t["T003"]["results"][g]["matched"]]==list("ADE")
    assert t["T010"]["reference"]==[["CA",13.86]]
    assert all(r["matched"] is False for r in t["T010"]["results"].values())


def test_pairwise_valid_pairs_only():
    from experiments.cloud_pairs import contrast
    matrix={("x","D"):{"kept":None}, ("x","E"):{"kept":True},
            ("y","D"):{"kept":False}, ("y","E"):{"kept":True}}
    change=contrast(matrix, ["x","y"], "D","E","kept")
    assert change["pairs"]==1 and change["unavailable"]==["x"] and change["improved"]==["y"]


def test_no_prompt_hash_forgiveness():
    from experiments.cloud_trace import Recorded
    r=Recorded([dict(role="coder",prompt_sha="a",prompt_bytes=5,limit=320,global_number=1)])
    with pytest.raises(ValueError,match="prompt_sha"):
        r(dict(role="coder",prompt_sha="b",prompt_bytes=5,limit=320))
    assert r.failed and r.i==0
