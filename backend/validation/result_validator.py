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

PLAUSIBILITY = """- Does the result plausibly answer the question? (empty results are
  suspicious unless the question could genuinely have no matches)"""

EVIDENCE_GUIDANCE = """- Compare requested output columns, units, filters, date boundaries, grouping,
  distinctness, and ordering with the SQL. Check whether a sort key was incorrectly
  projected. Distinguish customer attributes from transaction attributes.
- A small or tied value, an empty result, or fewer rows than an upper limit
  is not sufficient evidence of a mistake. The preview may be partial.
- Reject on a specific conflict in the supplied evidence. State that conflict
  in problem and suggest a correction that preserves every other requirement."""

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
        repair_history: List[Dict[str, Any]] = None, *, model=None, evidence=None,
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
    llm = model if model is not None else get_llm("validator")
    if model is None and os.getenv("ASKDATA_LOCAL_MODEL"):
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
    template = VALIDATION_PROMPT
    if evidence is None:
        evidence = os.getenv("ASKDATA_JUDGE_EVIDENCE") == "1"
    if evidence:
        template = template.replace(PLAUSIBILITY, EVIDENCE_GUIDANCE)
    if model is not None:
        template = template.replace(PLAUSIBILITY, "- Compare SQL with the question.")
        template += """
Never fail solely for low values, ties, empty output or fewer rows than a cap.
If uncertain return {{"verdict":"uncertain"}}. For fail also provide two exact,
nonempty quotes in question_quote and sql_quote, and conflict_type from:
projection, unit, filter, grouping, ordering, join, time, distinct, limit.
Identify a literal requirement violated by the SQL, not a guess about values."""
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm
    res = chain.invoke({
        "query": query,
        "schema": schema_text,
        "cot": json.dumps(cot, ensure_ascii=False),
        "sql": sql,
        "execution_result": json.dumps(exec_summary, ensure_ascii=False),
        "repair_history": json.dumps(repair_history, ensure_ascii=False),
    })
    if model is not None:
        return grounded_verdict(res.content, query, sql)
    return _parse_validation(res.content)


def grounded_verdict(text, query, sql):
    # Unverifiable criticism may ask for review, never spend a repair round.
    try:
        data = json.loads(text.strip().removeprefix("```json").removesuffix("```"))
    except (TypeError, ValueError, AttributeError, RecursionError):
        raise InvalidVerdict("Invalid evidence format") from None
    if isinstance(data, dict) and data.get("verdict") == "uncertain":
        return {"verdict": "uncertain"}
    verdict = _parse_validation(text)
    if verdict["verdict"] == "fail":
        import re
        if re.search(r"too (?:small|low|few)|many ties|fewer (?:than|rows)|unexpectedly empty|"
                     r"数值太小|并列太多|少于上限|结果为空", verdict["problem"], re.I):
            raise InvalidVerdict("Magnitude is not a conflict")
        quotes = [(data.get("question_quote"), query), (data.get("sql_quote"), sql)]
        kinds = ("projection", "unit", "filter", "grouping", "ordering", "join", "time", "distinct", "limit")
        if (data.get("conflict_type") not in kinds or
                not all(isinstance(q, str) and q.strip() and q in src for q, src in quotes)):
            raise InvalidVerdict("Unsupported criticism")
        verdict.update({k: data[k] for k in ("question_quote", "sql_quote", "conflict_type")})
    return verdict
