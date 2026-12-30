"""Run a model-generated query on a fresh read-only SQLite connection.

Policy and resource failures are terminal. Only a normal SQL execution error
can provide corrective feedback to the model. Request cancellation propagates.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import json
import math
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Dict, Any

from backend.core.runtime import current_context
from backend.sql.policy import ReadAuthorizer, SQLPolicyError, validate_sql
from config import DB_PATH

MAX_ROWS = 100
MAX_BYTES = 1_048_576
TIMEOUT_SECONDS = 5.0


def _failure(code, message, sql=""):
    return {
        "success": False, "columns": [], "rows": [], "row_count": 0,
        "truncated": False, "error": message, "error_code": code, "sql": sql,
    }


def _limits(max_rows, max_bytes, timeout_seconds):
    try:
        if max_rows is None:
            max_rows = int(os.getenv("ASKDATA_SQL_MAX_ROWS", MAX_ROWS))
        if max_bytes is None:
            max_bytes = int(os.getenv("ASKDATA_SQL_MAX_BYTES", MAX_BYTES))
        if timeout_seconds is None:
            timeout_seconds = float(os.getenv("ASKDATA_SQL_TIMEOUT_SECONDS", TIMEOUT_SECONDS))
        if (type(max_rows) is not int or max_rows <= 0
                or type(max_bytes) is not int or max_bytes <= 0
                or type(timeout_seconds) not in (int, float)
                or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError()
    except (ValueError, OverflowError):
        raise SQLPolicyError("Invalid SQL resource configuration.") from None
    return max_rows, max_bytes, timeout_seconds


def _size(values):
    # Bound the UTF-8 JSON payload (column names and rows). Reject BLOBs and
    # non-finite floats before they reach the judge or FastAPI's JSON encoder.
    try:
        return len(json.dumps(values, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError):
        raise SQLPolicyError("Unsupported SQL result type.") from None


def execute_sql(sql: str, db_path: str = DB_PATH, max_rows: int = None, *,
                allowlist=None, timeout_seconds=None, max_bytes=None) -> Dict[str, Any]:
    """Trusted keyword overrides support offline tests. Do not pass HTTP fields."""
    ctx = current_context()
    if ctx:
        ctx.check()
    start = time.monotonic()
    authorizer = None

    def expired():
        return time.monotonic() >= deadline or (ctx is not None and ctx.remaining() <= 0)

    def check_time():
        if ctx:
            ctx.check()
        if expired():
            raise TimeoutError()

    try:
        max_rows, max_bytes, timeout_seconds = _limits(max_rows, max_bytes, timeout_seconds)
        deadline = start + timeout_seconds
        policy = validate_sql(sql, allowlist=allowlist)
        check_time()
        # Treat file names as paths, never as user-supplied SQLite URI options.
        uri = Path(db_path).resolve().as_uri() + "?mode=ro"
        wait = min(deadline - time.monotonic(), ctx.remaining() if ctx else timeout_seconds)
        with closing(sqlite3.connect(uri, uri=True, timeout=max(0.0, min(1.0, wait)))) as conn:
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA trusted_schema = OFF")
            conn.set_progress_handler(expired, 1000)
            authorizer = ReadAuthorizer(conn, policy)
            conn.set_authorizer(authorizer)
            if hasattr(conn, "setlimit"):  # Python 3.11+
                conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, min(max(max_bytes, 4096), 1_000_000_000))
            check_time()
            cursor = conn.execute(sql)
            columns = [d[0] for d in cursor.description]
            used = _size(columns) + 2  # empty rows array
            if used > max_bytes:
                return _failure("sql_resource", "SQL result exceeded byte limit.")
            rows = []
            truncated = False
            for row in cursor:
                check_time()
                if len(rows) == max_rows:
                    truncated = True
                    break
                used += _size(row) + (2 if rows else 0)
                if used > max_bytes:
                    return _failure("sql_resource", "SQL result exceeded byte limit.")
                rows.append(list(row))
        check_time()

        return {
            "success": True,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "error": None,
            "error_code": None,
            "sql": sql,
        }
    except SQLPolicyError as exc:
        return _failure("sql_policy", str(exc))
    except (sqlite3.Error, sqlite3.Warning, TimeoutError) as exc:
        if ctx:
            ctx.check()  # re-raise request deadline outside SQLite's C callback
        if authorizer is not None and authorizer.denied:
            return _failure("sql_policy", "SQL access denied.")
        if isinstance(exc, TimeoutError) or expired():
            return _failure("sql_timeout", "SQL time limit exceeded.")
        if isinstance(exc, sqlite3.DataError):
            return _failure("sql_resource", "SQL result exceeded resource limit.")
        if isinstance(exc, (sqlite3.ProgrammingError, sqlite3.Warning)):
            return _failure("sql_policy", "Unsupported SQLite statement.")
        # Avoid forwarding arbitrary driver text or database values to the LLM.
        message = str(exc)
        if not message.startswith(("no such column:", "no such table:", "no such function:",
                                   "ambiguous column name:", "near ", "misuse of aggregate")):
            message = "SQLite could not execute the query."
        return _failure("sql_execution", message[:256], sql)

"""pretty-print a result dict for CLI output."""
def format_result(result: Dict[str, Any]) -> str:
    if not result["success"]:
        return f"SQL failed: {result['error']}"
    
    if result["row_count"] == 0:
        return "Query ran successfully but returned no rows."
    
    lines = [" | ".join(result["columns"]), "-" * 40]
    for r in result["rows"]:
        cells = []
        for v in r:
            cells.append(str(v))
        lines.append(" | ".join(cells))

    if result["truncated"]:
        lines.append(f"... (showing first {result['row_count']} rows)")

    return "\n".join(lines)

if __name__ == "__main__":
    good = """SELECT users.user_id, users.user_name, trade_summary.interest_rate
FROM users JOIN trade_summary ON users.user_id = trade_summary.user_id
WHERE trade_summary.interest_rate > 3.5"""

    print("=== valid SQL ===")
    r = execute_sql(good)
    print(format_result(r))

    print("\n=== bad column ===")
    print(format_result(execute_sql("SELECT nonexistent FROM users")))

    print("\n=== bad syntax ===")
    print(format_result(execute_sql("SELCT * FROM users")))

    print("\n=== empty result ===")
    print(format_result(execute_sql("SELECT * FROM users WHERE age > 999")))

    print("\n=== write blocked by read-only conn ===")
    print(format_result(execute_sql("DELETE FROM users")))
