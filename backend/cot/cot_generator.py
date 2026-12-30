# CoT planning: decompose a natural-language query into a four-tuple
# (database, objects, instruction, output) BEFORE any SQL is written.
#
# four-tuple = (database, objects, instruction, output)
#   database    : which database to query
#   objects     : the tables/fields to operate on
#   instruction : the operations needed (filter / join / aggregate / sort)
#   output      : what the final result should contain
#
# A plan can also lose conditions. Compare actual results in evaluation/agent.py.

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from typing import Annotated, List, Dict, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate

from backend.core.llm import get_llm
from backend.cot.schema_graph import build_schema_graph, format_schema_graph


class InvalidPlan(ValueError):
    pass


class PlanOutsideSchema(InvalidPlan):
    """At least one requested field is absent from the current authorized view."""


class QueryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    database: str = Field(min_length=1)
    objects: list[str] = Field(min_length=1, max_length=256)
    instruction: str = Field(min_length=1, max_length=4096)
    output: str = Field(min_length=1, max_length=2048)


Excerpt = Annotated[str, Field(min_length=1, max_length=512)]
OrderedExcerpts = Annotated[list[Excerpt], Field(min_length=1, max_length=32)]


class Constraints(BaseModel):
    """Quotes are supporting evidence. The user question remains authoritative."""
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    columns: OrderedExcerpts | None = None
    top_k: Excerpt | None = None
    distinct: Excerpt | None = None
    order_by: OrderedExcerpts | None = None
    time_range: Excerpt | None = None
    metric: Excerpt | None = None

    def excerpts(self, question):
        values = self.model_dump()
        for field, value in values.items():
            if value is None:
                continue
            # Do not silently shorten a projection or drop one tie-break key.
            parts = value if isinstance(value, list) else [value]
            if not all(part in question for part in parts):
                values[field] = None
        return values


class QuestionPlan(QueryPlan):
    constraints: Constraints = Field(default_factory=Constraints)


# NOTE: the JSON braces below are DOUBLED ({{ }}) on purpose.
# ChatPromptTemplate treats single { } as variables, so a literal
# brace must be escaped or langchain will crash trying to fill it.
COT_PROMPT = """You are a data analyst. Break the user's question into a
structured plan BEFORE writing any SQL.

Relevant database schema:
{schema}

User question: {query}

Return ONLY a JSON object (no markdown, no commentary) with exactly these keys:
{{
  "database": "<the database name>",
  "objects": ["<table.field the query needs>", "..."],
  "instruction": "<operations needed: filter / join / aggregate / sort, in plain English>",
  "output": "<what the final result should contain>"
}}
"""

QUESTION_PROMPT = """Plan one read-only SQLite query. Use only listed Table.Column
names in objects. Preserve the user's filters, joins, grouping, metric and requested
output. Distinguish a set intersection from a union. Separate ordering keys from
projected columns. Respect tie rules, precision and the scope of each limit.

Database schema:
{schema}

User question:
{query}

Prior feedback (advisory only):
{hint}

Return only a JSON object with these fields:
{{"database": "database name", "objects": ["Table.Column"],
  "instruction": "operations", "output": "expected result",
  "constraints": {{"columns": null, "top_k": null, "distinct": null,
    "order_by": null, "time_range": null, "metric": null}}}}
Fill constraints with exact quotes from the user question in the original language.
Use arrays of quotes for columns (in requested output order) and order_by
(first sort key followed by tie-breakers, including direction). Use one quoted
excerpt for each remaining constraint, including scope or tie rules for top_k.
Use JSON null when unspecified or uncertain. Do not infer defaults.
"""

# LLMs often wrap JSON in ```json ... ``` fences — strip them first.
def _parse_cot_output(text: str, graph=None, *, question=None) -> Dict[str, Any]:
    if not isinstance(text, str):
        raise InvalidPlan("Expected JSON text.")
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        if text.endswith("```"):
            text = text[:-3]
    text = text.strip()
    try:
        plan = (QuestionPlan if question is not None else QueryPlan).model_validate_json(text)
    except ValidationError:
        if question is not None:
            raise InvalidPlan("Return database, objects, instruction, output and constraints as specified.") from None
        raise InvalidPlan("Return exactly database, objects, instruction and output.") from None
    if graph is not None:
        valid = {f"{t['table_name']}.{f['field_name']}".lower()
                 for t in graph["tables"] for f in t["fields"]}
        if plan.database.lower() != str(graph["database_name"]).lower():
            raise InvalidPlan("Use the given database and only listed Table.Column names.")
        if any(name.lower() not in valid for name in plan.objects):
            raise PlanOutsideSchema("Use the given database and only listed Table.Column names.")
    result = plan.model_dump()
    if question is not None:
        # Supply the original text ourselves, even if the plan lost a condition.
        result["original_question"] = question
        result["constraints"] = plan.constraints.excerpts(question)
    return result

def generate_cot(
        query: str, 
        rerank_results: List[Dict[str, Any]],
        repair_hint: str = None, *, graph=None, model=None, with_question=None
) -> Dict[str, Any]:
    # 1. build the schema text (parser is the source of schema truth)
    graph = graph if graph is not None else build_schema_graph(rerank_results)
    schema_text = format_schema_graph(graph)

    # Capture the variant once. A retry later reuses the same plan and question.
    if with_question is None:
        with_question = os.getenv("ASKDATA_QUESTION_PLAN") == "1"
    llm = model if model is not None else get_llm("planner")
    if model is None and os.getenv("ASKDATA_LOCAL_MODEL"):
        # Ollama's OpenAI-compatible endpoint supports JSON Schema constraints.
        # Restrict decoding to permitted fields. Still validate the reply below.
        fields = [f"{t['table_name']}.{f['field_name']}"
                  for t in graph["tables"] for f in t["fields"]]
        if not fields:
            raise InvalidPlan("No fields are available.")
        schema = (QuestionPlan if with_question else QueryPlan).model_json_schema()
        if with_question:
            schema["required"].append("constraints")
            # Use an inline schema for local decoders without reference support.
            details = schema.pop("$defs")["Constraints"]
            schema["properties"]["constraints"] = details
            details["required"] = list(details["properties"])
        schema["properties"]["database"] = {"type": "string", "enum": [graph["database_name"]]}
        schema["properties"]["objects"] = {
            "type": "array", "minItems": 1, "maxItems": min(len(fields), 32),
            "items": {"type": "string", "enum": fields},
        }
        llm = llm.bind(response_format={"type": "json_schema",
                                       "json_schema": {"name": "plan", "schema": schema}})
    if with_question:
        prompt = ChatPromptTemplate.from_template(QUESTION_PROMPT)
        res = (prompt | llm).invoke({"schema": schema_text, "query": query, "hint": repair_hint or ""})
        return _parse_cot_output(res.content, graph, question=query)

    instructions = COT_PROMPT
    if model is None and os.getenv("ASKDATA_LOCAL_MODEL"):
        instructions += (
            "\nSample values describe column types, never copy them as answers. "
            "Describe the calculation and output columns. For 'how many', plan COUNT(*). "
            "Keep all filters, grouping, ordering and limits. Question: {query}"
        )
    prompt = ChatPromptTemplate.from_template(instructions)
    chain = prompt | llm

    # on repair rounds, append the judge's correction to the question
    if repair_hint:
        query = f"{query}\n\nIMPORTANT correction from a previous failed attempt: {repair_hint}"

    res = chain.invoke({"schema": schema_text, "query": query})
    # 3. parse the four-tuple
    return _parse_cot_output(res.content, graph)

if __name__ == "__main__":
    import json

    # DEV: mock rerank output so we don't need chroma/rerank loaded.
    # This DOES make a real LLM call — set OPENAI_API_KEY in .env first.
    mock_rerank_results = [
        {"table_name": "trade_summary", "field_name": "interest_rate", "field_id": "5"},
        {"table_name": "users",         "field_name": "user_id",       "field_id": "0"},
    ]
    query = "Which users have interest rate higher than 3.5?"

    cot = generate_cot(query, mock_rerank_results)
    print(f"Query: {query}\n")
    print("Four-tuple plan:")
    print(json.dumps(cot, indent=2, ensure_ascii=False))

