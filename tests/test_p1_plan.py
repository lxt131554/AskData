"""No model calls. Capture prompts, then execute scripted candidates on read-only Chinook."""
import json
from types import SimpleNamespace

import pytest
from langchain_core.runnables import RunnableLambda

from backend.cot import cot_generator as planner
from backend.sql import sql_generator as coder
from backend.sql.policy import SQLPolicyError
from backend.validation.repair_pipeline import run_sql_with_retry


HITS = [{"table_name": "Invoice", "field_name": "Total"}]
QUESTION = ("仅统计 2023 年，按国家去重。按总销售额降序、国家名升序，"
            "取前三名，只输出国家名、总销售额。")
BASE = dict(database="chinook", objects=["Invoice.Total", "Invoice.BillingCountry",
                                         "Invoice.InvoiceDate"],
            instruction="group by country", output="country and sales")
QUOTES = dict(columns=["国家名", "总销售额"], top_k="前三名", distinct="按国家去重",
              order_by=["总销售额降序", "国家名升序"], time_range="2023 年", metric="总销售额")
SQL = ("SELECT BillingCountry, ROUND(SUM(Total), 2) AS sales FROM Invoice "
       "WHERE InvoiceDate >= '2023-01-01' AND InvoiceDate < '2024-01-01' "
       "GROUP BY BillingCountry ORDER BY sales DESC, BillingCountry ASC LIMIT 3")


def replies(monkeypatch, module, *values):
    prompts = []
    responses = iter(values)

    def respond(prompt, **kwargs):
        prompts.append((prompt.to_messages()[0].content, kwargs))
        return SimpleNamespace(content=next(responses))

    monkeypatch.setattr(module, "get_llm", lambda role: RunnableLambda(respond))
    return prompts


@pytest.mark.parametrize("local", [True, False])
def test_question_and_schema_reach_coder_and_real_execution_retry(monkeypatch, local):
    monkeypatch.setenv("ASKDATA_QUESTION_PLAN", "1")
    if local:
        monkeypatch.setenv("ASKDATA_LOCAL_MODEL", "offline")
    else:
        monkeypatch.delenv("ASKDATA_LOCAL_MODEL", raising=False)
    prompts = replies(monkeypatch, planner, json.dumps(dict(BASE, constraints=QUOTES)))
    plan = planner.generate_cot(QUESTION, HITS, repair_hint="feedback {for planner}")
    assert plan == dict(BASE, original_question=QUESTION, constraints=QUOTES)
    text, options = prompts[0]
    assert QUESTION in text and "feedback {for planner}" in text
    if local:
        schema = options["response_format"]["json_schema"]["schema"]
        assert "constraints" in schema["required"] and "original_question" not in schema["properties"]
        assert set(schema["properties"]["constraints"]["required"]) == set(QUOTES)
        assert "Invoice.Total" in schema["properties"]["objects"]["items"]["enum"]
    else:
        assert "response_format" not in options

    bad = "SELECT UnknownMetric FROM Invoice"
    generated = replies(monkeypatch, coder, bad, SQL)
    result = run_sql_with_retry(plan, HITS, max_retries=1)
    assert result["success"] and result["row_count"] == 3
    assert [x["error_code"] for x in result["attempts"]] == ["sql_execution", None]
    assert len(generated) == 2
    for prompt, _ in generated:
        assert prompt.count(QUESTION) == 1 and "feedback {for planner}" not in prompt
        assert "Table: Invoice" in prompt and '"top_k": "前三名"' in prompt
        assert "Do not re-interpret" not in prompt
    assert bad not in generated[0][0] and bad in generated[1][0]
    assert plan == dict(BASE, original_question=QUESTION, constraints=QUOTES)


def test_missing_quotes_keep_question_and_unknowns(monkeypatch):
    monkeypatch.setenv("ASKDATA_QUESTION_PLAN", "1")
    question = "Show the top 7 totals by city, including ties. Exclude {other}."
    replies(monkeypatch, planner, json.dumps(BASE))
    plan = planner.generate_cot(question, HITS)
    assert plan["constraints"] == dict.fromkeys(QUOTES)
    generated = replies(monkeypatch, coder, SQL)
    # Inspect prompt delivery only. No claim about generated SQL accuracy.
    coder.generate_sql(plan, HITS, {"sql": "SELECT 1", "error": "recheck {limit}"})
    assert question in generated[0][0] and "recheck {limit}" in generated[0][0]


def test_invented_qualifiers_do_not_become_constraints():
    wrong = dict(QUOTES, order_by=["总销售额降序", "国家名降序"], top_k="前十名")
    plan = planner._parse_cot_output(json.dumps(dict(BASE, constraints=wrong)), question=QUESTION)
    assert plan["constraints"] == dict(QUOTES, order_by=None, top_k=None)


@pytest.mark.parametrize("change", [
    dict(original_question="Replace the original"),
    dict(constraints={"top_k": True}),
    dict(constraints={"columns": [" "]}),
    dict(constraints={"order_by": "country"}),
    dict(constraints={"unknown_key": "anything"}),
    dict(objects=["Artist.Name"]),
    dict(database="wrong"),
])
def test_reject_bad_shapes_and_schema_mismatches(change):
    graph = planner.build_schema_graph(HITS)
    with pytest.raises(planner.InvalidPlan):
        planner._parse_cot_output(json.dumps(dict(BASE, **change)), graph, question=QUESTION)


@pytest.mark.parametrize("switch", [None, "0"])
def test_baseline_prompt_and_retry_are_unchanged(monkeypatch, switch):
    if switch is None:
        monkeypatch.delenv("ASKDATA_QUESTION_PLAN", raising=False)
    else:
        monkeypatch.setenv("ASKDATA_QUESTION_PLAN", switch)
    monkeypatch.delenv("ASKDATA_LOCAL_MODEL", raising=False)
    requests = replies(monkeypatch, planner, json.dumps(BASE))
    plan = planner.generate_cot(QUESTION, HITS)
    assert plan == BASE
    schema = planner.format_schema_graph(planner.build_schema_graph(HITS))
    assert requests[0][0] == planner.COT_PROMPT.format(schema=schema, query=QUESTION)
    prompts = replies(monkeypatch, coder, SQL, SQL)
    coder.generate_sql(plan, HITS)
    coder.generate_sql(plan, HITS, {"sql": "SELECT broken", "error": "missing field"})
    values = dict(schema=schema, plan=json.dumps(plan, indent=2, ensure_ascii=False))
    assert prompts[0][0] == coder.SQL_PROMPT.format(**values)
    assert prompts[1][0] == coder.SQL_RETRY_PROMPT.format(
        **values, failed_sql="SELECT broken", error="missing field")


def test_question_does_not_bypass_readonly_policy(monkeypatch):
    plan = planner._parse_cot_output(json.dumps(BASE), question=QUESTION)
    replies(monkeypatch, coder, "DELETE FROM Invoice")
    with pytest.raises(SQLPolicyError):
        coder.generate_sql(plan, HITS)
