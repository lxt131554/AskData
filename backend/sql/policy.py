"""SQL admission for SQLite. Validate structure, then authorize resolved reads.

The deployment (never the question or model) controls ASKDATA_SQL_ALLOWLIST.
Example: {"Track": ["TrackId", "Name"], "Album": ["*"]}. Missing configuration
allows ordinary user tables in main. An empty object allows no table reads.
"""
import json
import os
import sqlite3
import string
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import traverse_scope


class SQLPolicyError(ValueError):
    """Terminal failure. Messages must not include SQL, schema or row values."""


@dataclass(frozen=True)
class ReadPolicy:
    allowed: dict[str, frozenset[str]] | None
    cte_names: frozenset[str]


_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
_READ_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)
_PROHIBITED = (exp.DML, exp.DDL, exp.Command, exp.Into, exp.Pragma, exp.Attach, exp.Detach)
_FUNCTIONS = frozenset("""
    abs acos acosh asin asinh atan atan2 atanh avg ceil ceiling char coalesce
    concat concat_ws cos cosh count cume_dist current_date current_time current_timestamp
    date datetime degrees dense_rank exp first_value floor glob group_concat ifnull
    iif instr julianday lag last_value lead length like ln log log10 log2 lower
    ltrim max min mod nth_value ntile nullif percent_rank pi pow power radians
    random rank replace round row_number rtrim sign sin sinh sqrt strftime
    string_agg substr substring sum tan tanh time timediff total trim trunc typeof
    unicode unixepoch upper
""".split())


def _identifier(value: str) -> str:
    # SQLite folds ASCII alone. Unicode casefold could merge distinct columns.
    return value.translate(_ASCII_LOWER)


def _configured_allowlist(allowlist):
    if allowlist is None:
        raw = os.environ.get("ASKDATA_SQL_ALLOWLIST")
        if raw is None:
            return None
        try:
            allowlist = json.loads(raw)
        except (ValueError, RecursionError):
            raise SQLPolicyError("Invalid SQL access configuration.") from None

    if not isinstance(allowlist, dict):
        raise SQLPolicyError("Invalid SQL access configuration.")
    result = {}
    for table, fields in allowlist.items():
        if (not isinstance(table, str) or not table or _identifier(table) in result
                or not isinstance(fields, list) or not fields
                or any(not isinstance(f, str) or not f for f in fields)
                or ("*" in fields and len(fields) != 1)):
            raise SQLPolicyError("Invalid SQL access configuration.")
        result[_identifier(table)] = frozenset(map(_identifier, fields))
    return result


def validate_sql(sql: str, *, allowlist=None) -> ReadPolicy:
    """Check one SQLite query. Actual column privileges require the executor."""
    allowed = _configured_allowlist(allowlist)
    if not isinstance(sql, str) or len(sql) > 16_384 or not sql.strip() or "\x00" in sql:
        raise SQLPolicyError("Invalid SQL statement.")
    try:
        # Suppress SQL text in parser warnings for unsupported commands.
        statements = [
            node for node in sqlglot.parse(sql, read="sqlite", error_message_context=0)
            if node is not None and not isinstance(node, exp.Semicolon)
        ]
        if len(statements) != 1 or not isinstance(statements[0], _READ_ROOTS):
            raise SQLPolicyError("Expected one read-only SELECT.")
        root = statements[0]
        if root.find(*_PROHIBITED):
            raise SQLPolicyError("Only read-only queries are allowed.")
        for table in root.find_all(exp.Table):
            if (not isinstance(table.this, exp.Identifier) or table.catalog
                    or _identifier(table.db) not in ("", "main")
                    or _identifier(table.name).startswith(("sqlite_", "pragma_"))):
                raise SQLPolicyError("SQL source is not permitted.")
        for func in root.find_all(exp.Anonymous):
            if _identifier(func.name) not in _FUNCTIONS:
                raise SQLPolicyError("SQL function is not permitted.")
        if allowed is not None:
            # Unused CTEs and implicit joins may skip SQLITE_READ callbacks.
            for scope in traverse_scope(root):
                ctes = {_identifier(name) for name in scope.cte_sources}
                for table in scope.tables:
                    name = _identifier(table.name)
                    if (table.db or name not in ctes) and name not in allowed:
                        raise SQLPolicyError("SQL source is not permitted.")
            if any("*" not in fields for fields in allowed.values()):
                for join in root.find_all(exp.Join):
                    if join.args.get("using") or join.args.get("method") == "NATURAL":
                        raise SQLPolicyError("Use explicit ON clauses with column permissions.")
    except (SqlglotError, RecursionError):
        raise SQLPolicyError("Invalid SQLite query.") from None
    return ReadPolicy(allowed, frozenset(_identifier(cte.alias) for cte in root.find_all(exp.CTE)))


class ReadAuthorizer:
    """Second check at SQLite prepare time, after star expansion and alias binding."""

    def __init__(self, conn, policy: ReadPolicy):
        objects = {_identifier(row[1]): row[2] for row in conn.execute("PRAGMA main.table_list")}
        if not objects:
            raise SQLPolicyError("SQL access checks require SQLite 3.37 or later.")
        self.tables = {name for name, kind in objects.items()
                       if kind == "table" and not name.startswith("sqlite_")}
        self.allowed = policy.allowed
        self.ctes = policy.cte_names.difference(objects)
        self.denied = False

    def __call__(self, action, first, second, database, source):
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and _identifier(second or "") in _FUNCTIONS:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and database in (None, "main"):
            table = _identifier(first or "")
            # e.g. COUNT(*) FROM a recursive CTE with no physical source.
            if table in self.ctes and database is None and second == "":
                return sqlite3.SQLITE_OK
            if table in self.tables:
                if self.allowed is None:
                    return sqlite3.SQLITE_OK
                fields = self.allowed.get(table)
                # COUNT(*) checks the table with an empty column name.
                if fields and ("*" in fields or not second or _identifier(second) in fields):
                    return sqlite3.SQLITE_OK
        self.denied = True
        return sqlite3.SQLITE_DENY
