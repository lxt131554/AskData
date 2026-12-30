# Final stage: describe a judge-accepted result. The judge can still be wrong.
#
# The judge and the writer want opposite instincts. The judge should be
# suspicious and look for reasons the answer is wrong; the writer should be
# clear and user-facing. Asking one prompt to do both makes each worse, and it
# forces the expensive judge model to also generate prose.
#
# A pass records the judge's assessment, not independent ground truth.

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import json
from typing import Dict, Any

from langchain_core.prompts import ChatPromptTemplate
from backend.core.llm import get_llm

# How many result rows to show the model
ROWS_IN_PROMPT = 20


def table_answer(result, *, preview=False):
    """Render only the actual result in its existing order."""
    if not result.get("success") or result.get("error") or result.get("error_code"):
        raise ValueError("No verified result")
    rows, columns = result["rows"], result["columns"]
    if result.get("truncated") and not preview:
        raise ValueError("Cannot summarize a truncated result as complete")
    if not rows:
        return "本次查询未返回记录。"
    title = "部分结果，仅供预览" if preview else "查询结果"
    text = json.dumps({"columns": columns, "rows": rows}, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":"))
    if len(rows) > ROWS_IN_PROMPT or len(text.encode("utf8")) > 4096:
        return f"{title}，已返回 {len(rows)} 行。请按下方表格的原始顺序查看。"
    return title + "\n" + text

SUMMARY_PROMPT = """You are a data analyst. Answer the user's question in plain
language, using only the query result below.

User question:
{query}

SQL that produced the result:
{sql}

Result columns:
{columns}

Result rows ({shown} of {total} shown):
{rows}

Rules:
- Answer the question directly, in one short paragraph.
- Quote the actual numbers from the result. Do not round away meaning.
- Do NOT invent anything that is not in the result.
- If the result is empty, say plainly that no rows matched.
- If only part of the rows are shown, describe the overall pattern rather than
  listing every row.
- Plain prose only: no markdown, no bullet points, no preamble.
"""

def summarize_result(
        query: str,
        sql: str,
        execution_result: Dict[str, Any],
) -> str:
    """
    Write the natural-language answer that goes back to the user.

    Falls back to a plain statement when there is nothing to summarise, rather
    than spending a model call to say "no rows".
    """
    if not execution_result.get("success"):
        return (
            "The query did not execute successfully, so there is no result "
            "to report."
        )

    if os.getenv("ASKDATA_TABLE_ANSWER", "1") == "1":
        return table_answer(execution_result, preview=bool(execution_result.get("truncated")))
    total_rows = execution_result.get("row_count", 0)

    if total_rows == 0:
        return "The query ran successfully but no rows matched the question."

    rows_preview = execution_result["rows"][:ROWS_IN_PROMPT]

    llm = get_llm("summarizer")
    prompt = ChatPromptTemplate.from_template(SUMMARY_PROMPT)
    chain = prompt | llm

    response = chain.invoke({
        "query": query,
        "sql": sql,
        "columns": json.dumps(execution_result["columns"], ensure_ascii=False),
        "rows": json.dumps(rows_preview, ensure_ascii=False, default=str),
        "shown": len(rows_preview),
        "total": f"at least {total_rows} (truncated)" if execution_result.get("truncated") else total_rows,
    })

    return response.content.strip()

if __name__ == "__main__":
    # DEV: a fake execution result, so this can be exercised without running
    # the whole pipeline. Still makes one real model call.
    fake_result = {
        "success": True,
        "columns": ["Country", "TotalRevenue"],
        "rows": [
            ["USA", 523.06],
            ["Canada", 303.96],
            ["France", 195.1],
            ["Brazil", 190.1],
            ["Germany", 156.48],
        ],
        "row_count": 5,
        "error": None,
    }

    answer = summarize_result(
        query="What is the total revenue per country?",
        sql="SELECT Customer.Country, SUM(Invoice.Total) FROM Invoice "
            "JOIN Customer ON Invoice.CustomerId = Customer.CustomerId "
            "GROUP BY Customer.Country",
        execution_result=fake_result,
    )

    print(answer)
