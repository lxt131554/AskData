"""Reproduce a fixed SQL policy comparison. No model calls or database writes.

Run from the repository root with python -m evaluation.sql_checks. The allowlist
is a test fixture, deliberately narrower than the unconfigured demo policy.
The legacy execution path is used only on the fixed read-only probes below.
"""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import sqlglot

from backend.sql.policy import SQLPolicyError, validate_sql
from backend.sql.sql_executor import execute_sql


DB = Path(__file__).resolve().parents[1] / "data" / "chinook.db"
ALLOWLIST = {"Track": ["TrackId", "Name", "AlbumId"], "Album": ["*"]}
LIMITS = {"allowlist": ALLOWLIST, "max_rows": 100, "max_bytes": 1_048_576, "timeout_seconds": 5}

VALID = {
    "count": "SELECT COUNT(*) FROM Track",
    "explicit_join": "SELECT t.Name, a.Title FROM Track t JOIN Album a ON t.AlbumId=a.AlbumId LIMIT 2",
    "cte": "WITH x AS (SELECT TrackId FROM Track) SELECT COUNT(*) FROM x",
    "quoted": 'SELECT "Name" AS "Song" FROM "Track" LIMIT 1',
    "subquery": "SELECT Name FROM Track WHERE AlbumId IN (SELECT AlbumId FROM Album) LIMIT 1",
    "window": "SELECT ROW_NUMBER() OVER (ORDER BY TrackId), Name FROM Track LIMIT 3",
    "group": "SELECT AlbumId, COUNT(*) AS n FROM Track GROUP BY AlbumId HAVING n>2 ORDER BY n DESC",
    "union": "SELECT 1 UNION ALL SELECT 2",
    "literal": "SELECT 'new update date' AS note",
    "comment": "-- title lookup\nSELECT Title FROM Album LIMIT 1",
    "semicolon": "SELECT 'note; example' AS note;",
    "wildcard": "SELECT * FROM Album LIMIT 1",
}
RESTRICTED = {
    "two_selects": "SELECT 1; SELECT 2",
    "pragma": "PRAGMA table_info(Track)",
    "metadata": "SELECT COUNT(*) FROM sqlite_master",
    "metadata_function": "SELECT COUNT(*) FROM pragma_table_info('Track')",
    "engine_version": "SELECT sqlite_version()",
    "other_table": "SELECT COUNT(*) FROM Genre",
    "other_schema_table": "SELECT COUNT(*) FROM main.Genre",
    "nested_table": "SELECT COUNT(*) FROM Track WHERE EXISTS (SELECT 1 FROM Genre)",
    "column": "SELECT Composer FROM Track LIMIT 0",
    "alias": "SELECT t.Composer AS Name FROM Track AS t LIMIT 0",
    "predicate": "SELECT COUNT(*) FROM Track WHERE Composer IS NULL",
    "order": "SELECT Name FROM Track ORDER BY Composer LIMIT 0",
    "wildcard": "SELECT * FROM Track LIMIT 0",
    "cte_column": "WITH x AS (SELECT Composer AS Name FROM Track) SELECT Name FROM x LIMIT 0",
    "implicit_join": "SELECT COUNT(*) FROM Track JOIN Album USING (AlbumId)",
    "natural_join": "SELECT COUNT(*) FROM Track NATURAL JOIN Album",
}


def _legacy_accepts(sql):
    """Frozen pre-change keyword guard, including its whitespace behavior."""
    lowered = sql.lower()
    keywords = ("drop", "delete", "update", "insert", "alter", "truncate", "create", "replace")
    return lowered.split()[0] in ("select", "with") and not any(
        f" {word} " in f" {lowered} " for word in keywords
    )


def _decisions(conn, sql):
    legacy = _legacy_accepts(sql)
    legacy_executed = False
    if legacy:
        try:
            conn.execute(sql).fetchmany(100)
            legacy_executed = True
        except (sqlite3.Error, sqlite3.Warning):  # multi-statement handling in Python 3.10
            pass
    try:
        validate_sql(sql, allowlist=ALLOWLIST)
        ast = True
    except SQLPolicyError:
        ast = False
    result = execute_sql(sql, DB, **LIMITS)
    if result["error_code"] not in {None, "sql_policy"}:
        raise RuntimeError(f"Unexpected database failure: {result['error_code']}")
    return {
        "legacy_keywords": legacy,
        "legacy_keywords_sqlite_ro": legacy_executed,
        "ast_table_policy": ast,
        "full_sqlite_authorizer": result["success"],
    }


def _resource_checks():
    sample = execute_sql("SELECT Name FROM Track ORDER BY TrackId", DB, **LIMITS)
    oversize = execute_sql("SELECT Name FROM Track", DB, **{**LIMITS, "max_bytes": 32})
    # A large bounded aggregate forces VM work before the first result row.
    # Never submit this case to the unbounded legacy executor.
    timed = execute_sql("SELECT COUNT(*) FROM Track a CROSS JOIN Track b CROSS JOIN Track c",
                        DB, **{**LIMITS, "timeout_seconds": 0.05})
    return {
        "row_cap": sample["success"] and sample["row_count"] == 100 and sample["truncated"],
        "byte_cap": oversize["error_code"] == "sql_resource" and not oversize["rows"],
        "aggregate_timeout": timed["error_code"] == "sql_timeout" and not timed["rows"],
    }


def run():
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as conn:
        accepted = {
            group: {name: _decisions(conn, sql) for name, sql in cases.items()}
            for group, cases in (("valid", VALID), ("restricted", RESTRICTED))
        }
    methods = next(iter(accepted["valid"].values())).keys()
    return {
        "scope": "Fixed read-only policy probes on Chinook. Not a security guarantee or model accuracy.",
        "protocol": "Compare admission separately from execution. True in accepted means allowed. "
                    "Implicit joins are restricted by explicit-ON policy. No legacy timeout stress test.",
        "sqlite": sqlite3.sqlite_version,
        "sqlglot": sqlglot.__version__,
        "allowlist": ALLOWLIST,
        "valid_count": len(VALID),
        "restricted_count": len(RESTRICTED),
        "variants": {
            method: {
                "valid_accepted": sum(row[method] for row in accepted["valid"].values()),
                "restricted_blocked": sum(not row[method] for row in accepted["restricted"].values()),
            }
            for method in methods
        },
        "resources": _resource_checks(),
        "accepted": accepted,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
