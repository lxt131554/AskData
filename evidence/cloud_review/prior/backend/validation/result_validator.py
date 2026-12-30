# v2 LLM judge: given the FULL execution trace, decide whether the final
# result actually answers the user's question.
#
# WHY THIS EXISTS: v1 only catches SQL that CRASHES. But the worst failures
# run fine and return a wrong answer (bad join, missed filter, wrong table etc
# no DB error exists for those — only an LLM comparing query vs. result
# can catch them, locate WHICH stage went wrong, and route the repair.

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import json
from typing import List, Dict, Any

from langchain_core.prompts import ChatPromptTemplate
from backend.core.llm import get_llm

VALID_MODULES = ("schema_retrieval", "cot_generation", "sql_generation", "sql_execution")

VALIDATION_PROMPT = """You are a strict QA judge for a Text2SQL system.
Given the full execution trace below, decide whether the final result
correctly answers the user's question.

User question:
{query}

Schema used:
{schema}

CoT plan:
{cot}

SQL executed:
{sql}

Execution result:
{execution_result}

Previous repair attempts (empty if none):
{repair_history}

Judge carefully:
- Did the plan capture ALL conditions in the question?
- Does the SQL faithfully implement the plan?
- Does the result plausibly answer the question? (empty results are
  suspicious unless the question could genuinely have no matches)

Return ONLY a JSON object, no markdown fences:
If correct:
{{"verdict": "pass", "reason": "<one sentence on why this answers the question>"}}
If wrong:
{{"verdict": "fail",
  "error_stage": "<Schema retrieval | CoT planning | SQL generation | SQL execution>",
  "problem": "<what went wrong, concretely>",
  "callback_module": "<schema_retrieval | cot_generation | sql_generation | sql_execution>",
  "suggestion": "<specific fix for that module to apply>"}}
"""

class InvalidVerdict(ValueError):
    """A malformed judge reply is not evidence that SQL needs repair."""


def _parse_validation(text: str) -> Dict[str, Any]:
    if not isinstance(text, str):
        raise InvalidVerdict("Expected a JSON object")
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3].strip()
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        raise InvalidVerdict("Malformed verdict") from None
    if isinstance(data, dict):
        if data.get("verdict") == "pass" and isinstance(data.get("reason"), str) and data["reason"].strip():
            return {"verdict": "pass", "reason": data["reason"]}
        if (data.get("verdict") == "fail" and data.get("callback_module") in VALID_MODULES
                and all(isinstance(data.get(k), str) and data[k].strip()
                        for k in ("error_stage", "problem", "suggestion"))):
            return {key: data[key] for key in ("verdict", "callback_module", "error_stage",
                                               "problem", "suggestion")}
    raise InvalidVerdict("Incomplete verdict")


def validate_result(
        query: str,
        schema_text: str,
        cot: Dict[str, Any],
        sql: str,
        execution_result: Dict[str, Any],
        repair_history: List[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if repair_history is None:
        repair_history = []

    # keep the trace compact as judge doesn't need 100 rows to judge
    exec_summary = {
        "success": execution_result["success"],
        "error": execution_result["error"],
        "columns": execution_result["columns"],
        "row_count": execution_result["row_count"],
        "truncated": execution_result.get("truncated", False),
        "rows_preview": execution_result["rows"][:10],
    }

    # the strong model: judging "this ran fine but is it the RIGHT answer?"
    # is a harder call than writing the SQL was
    llm = get_llm("validator")
    if os.getenv("ASKDATA_LOCAL_MODEL"):
        def verdict_schema(value, fields):
            properties = {"verdict": {"type": "string", "enum": [value]}}
            properties.update({key: {"type": "string", "minLength": 1} for key in fields})
            if value == "fail":
                properties["callback_module"]["enum"] = list(VALID_MODULES)
            return {"type": "object", "properties": properties,
                    "required": list(properties), "additionalProperties": False}
        schema = {"oneOf": [verdict_schema("pass", ["reason"]),
                            verdict_schema("fail", ["error_stage", "problem",
                                                    "callback_module", "suggestion"])]}
        llm = llm.bind(response_format={"type": "json_schema",
                                       "json_schema": {"name": "verdict", "schema": schema}})
    prompt = ChatPromptTemplate.from_template(VALIDATION_PROMPT)
    chain = prompt | llm
    res = chain.invoke({
        "query": query,
        "schema": schema_text,
        "cot": json.dumps(cot, ensure_ascii=False),
        "sql": sql,
        "execution_result": json.dumps(exec_summary, ensure_ascii=False),
        "repair_history": json.dumps(repair_history, ensure_ascii=False),
    })
    return _parse_validation(res.content)
