# v1 repair loop: retry only the SQL-generation stage.
#
# if the SQL fails to execute, feed (failed sql + db error) back to the
# generator and try again, up to MAX_RETRIES times.
#
# The outer loop in full_repair.py handles semantic validation separately.

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import json
from backend.core.runtime import current_context
from backend.sql.policy import SQLPolicyError
from sqlglot import parse_one
from sqlglot.errors import SqlglotError


def fingerprint(sql):
    try:
        return parse_one(sql, read="sqlite").sql(dialect="sqlite", comments=False, normalize=True)
    except (SqlglotError, RecursionError):
        return sql.strip()

from typing import List, Dict, Any

from backend.sql.sql_generator import generate_sql
from backend.sql.sql_executor import execute_sql, format_result, _failure

MAX_RETRIES = 2

"""
returns the executor's result dict, plus an "attempts" list showing
every SQL tried and its outcome — great for debugging AND for the demo
(the retry history is visible proof the self-repair loop works).
"""
def run_sql_with_retry(
        cot: Dict[str, Any],
        rerank_results: List[Dict[str, Any]],
        max_retries: int = MAX_RETRIES,
        error_feedback: Dict[str, str] = None, *, failed_sql=None, request=None
) -> Dict[str, Any]:
    if max_retries < 0:
        raise ValueError("max_retries must be nonnegative")
    attempts = getattr(request, "current_attempts", [])
    failed = set() if failed_sql is None else failed_sql
    ctx = current_context()
    for attempt in range(max_retries + 1):
        if ctx:
            ctx.check()
        try:
            sql = generate_sql(cot, rerank_results, error_feedback,
                               **(request.coder_options() if request else {}))
            key = fingerprint(sql)
            if key in failed:
                result = _failure("repeated_sql", "Previously rejected SQL repeated.")
            else:
                result = execute_sql(sql, **(request.sql_options() if request else {}))
        except SQLPolicyError:
            result = _failure("sql_policy", "SQL rejected by policy.")
        attempts.append({"attempt": attempt + 1, "sql": result.get("sql", ""),
                         "success": result["success"], "error": result.get("error"),
                         "error_code": result.get("error_code")})
        if result["success"] or result.get("error_code") not in (None, "sql_execution"):
            break
        failed.add(key)
        error_feedback = {"sql": sql, "error": result["error"]}
    result["attempts"] = attempts
    return result


if __name__ == "__main__":
    # end-to-end run: CoT -> SQL -> execute (with retry).
    # makes real LLM calls.
    from backend.cot.cot_generator import generate_cot

    mock_rerank_results = [
        {"table_name": "trade_summary", "field_name": "interest_rate", "field_id": "5"},
        {"table_name": "users",         "field_name": "user_id",       "field_id": "0"},
    ]
    query = "Which users have interest rate higher than 3.5?"

    print(f"Query: {query}\n")
    cot = generate_cot(query, mock_rerank_results)
    print("Plan:")
    print(json.dumps(cot, indent=2, ensure_ascii=False))

    result = run_sql_with_retry(cot, mock_rerank_results)

    print(f"\nAttempts: {len(result['attempts'])}")
    for a in result["attempts"]:
        status = "OK" if a["success"] else f"FAILED ({a['error']})"
        print(f"  [{a['attempt']}] {status}")

    print("\nFinal result:")
    print(format_result(result))
