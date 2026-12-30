"""Offline checks using the bundled database in read-only mode."""
import json
import os
import sqlite3
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from backend.core.runtime import RunContext, RunStopped, use_context
from backend.sql.policy import SQLPolicyError, validate_sql
from backend.sql.sql_executor import execute_sql, format_result
from backend.sql.sql_generator import _assert_read_only, _clean_sql, generate_sql
from evaluation.sql_checks import ALLOWLIST, DB, RESTRICTED, VALID, run


class TestSQLPolicy(unittest.TestCase):
    def setUp(self):
        clean = patch.dict(os.environ)
        clean.start()
        self.addCleanup(clean.stop)
        for key in list(os.environ):
            if key.startswith("ASKDATA_SQL_"):
                del os.environ[key]

    def test_one_fenced_response_only(self):
        sql = "SELECT COUNT(*) FROM Track"
        for model_text in (
            f"```sql\n{sql};\n```",
            f"Here is the SQL:\r\n```SQLite\r\n{sql}\r\n```\r\nThis counts the tracks.",
            f"以下是查询语句。\n```\n{sql}\n```\n该查询统计曲目数量。",
        ):
            self.assertEqual(_clean_sql(model_text), sql)
        for model_text in (
            "```sql\nSELECT 1\n```\n```sql\nSELECT 2\n```",
            "```sql\nSELECT 1\n```\nSELECT 2",
            "SELECT 2;\n```sql\nSELECT 1\n```",
            "```sql\nSELECT 1\n```\n另附SELECT 2",
            "```sql\nSELECT 1",
            "```python\nSELECT 1\n```",
        ):
            with self.subTest(text=model_text), self.assertRaises(SQLPolicyError):
                _clean_sql(model_text)

    def test_extracted_query_is_still_checked_by_generator(self):
        response = SimpleNamespace(content="```sql\nSELECT 1; SELECT 2;\n```\nExplanation.")
        with patch("backend.sql.sql_generator.build_schema_graph", return_value={}), \
                patch("backend.sql.sql_generator.format_schema_graph", return_value=""), \
                patch("backend.sql.sql_generator.get_llm", return_value=RunnableLambda(lambda q: response)):
            with self.assertRaises(SQLPolicyError):
                generate_sql({}, [])

    def test_structure_before_connecting(self):
        # These are only parser inputs. Any database connection fails this test.
        with patch("backend.sql.sql_executor.sqlite3.connect") as connect:
            for sql in (
                "", None, "SELECT 1; SELECT 2", "SELECT 1\x00", "PRAGMA table_info(Track)",
                "DELETE FROM Track", "UPDATE Track SET Name='x'", "SELECT 1 INTO t",
                "WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x",
                "WITH x AS (SELECT 1) UPDATE t SET x=0", "SELECT COUNT(*) FROM sqlite_master",
                "SELECT * FROM aux.Track", "SELECT * FROM pragma_table_info('Track')",
                "SELECT 'broken", "SELECT " + "1" * 16_384,
            ):
                with self.subTest(sql=repr(sql)[:48]):
                    with self.assertRaises(SQLPolicyError):
                        _assert_read_only(sql)
                    self.assertEqual(execute_sql(sql, DB)["error_code"], "sql_policy")
            connect.assert_not_called()

    def test_chinook_default_and_query_only_connection(self):
        calls = []
        original = sqlite3.connect

        def instrument(*args, **kwargs):
            calls.append((args, kwargs))
            return original(*args, **kwargs)

        with patch("backend.sql.sql_executor.sqlite3.connect", side_effect=instrument):
            result = execute_sql("SELECT COUNT(*) FROM Track", DB)
        self.assertEqual(result["rows"], [[3503]])
        self.assertIsNone(result["error_code"])
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][0][0].endswith("?mode=ro"))
        self.assertTrue(calls[0][1]["uri"])

    def test_valid_expressions(self):
        for label, sql in VALID.items():
            with self.subTest(label=label):
                result = execute_sql(sql, DB, allowlist=ALLOWLIST)
                self.assertTrue(result["success"], result["error"])
        result = execute_sql("WITH x AS (SELECT t.Name FROM track t) "
                             "SELECT COUNT(*) FROM X; -- comment", DB, allowlist=ALLOWLIST)
        self.assertEqual(result["rows"], [[3503]])
        result = execute_sql("WITH RECURSIVE seq(i) AS "
                             "(SELECT 1 UNION ALL SELECT i+1 FROM seq WHERE i<4) "
                             "SELECT COUNT(*) FROM seq", DB, allowlist={})
        self.assertEqual(result["rows"], [[4]])

    def test_restricted_cases_are_redacted(self):
        for label, sql in RESTRICTED.items():
            with self.subTest(label=label):
                result = execute_sql(sql, DB, allowlist=ALLOWLIST)
                self.assertEqual(result["error_code"], "sql_policy")
                self.assertFalse(result["success"])
                self.assertFalse(result["rows"])
                self.assertFalse(result["columns"])
                self.assertEqual(result["sql"], "")
                self.assertNotIn("Composer", json.dumps(result))
                self.assertNotIn(sql, format_result(result))

    def test_permission_configuration(self):
        os.environ["ASKDATA_SQL_ALLOWLIST"] = '{"tRaCk":["nAmE"]}'
        self.assertTrue(execute_sql("SELECT Name FROM Track LIMIT 1", DB)["success"])
        sql = "SELECT Milliseconds FROM Track LIMIT 1"
        self.assertEqual(execute_sql(sql, DB)["error_code"], "sql_policy")
        with self.assertRaises(SQLPolicyError):
            validate_sql("SELECT COUNT(*) FROM Album")
        self.assertEqual(execute_sql("SELECT COUNT(*) FROM Track", DB, allowlist={})["error_code"],
                         "sql_policy")
        for value in ("", "null", "[]", '{"Track":"*"}', '{"Track":[]}',
                      '{"Track":["*","Name"]}', '{"Track":["Name"],"track":["*"]}'):
            with self.subTest(value=value):
                os.environ["ASKDATA_SQL_ALLOWLIST"] = value
                self.assertEqual(execute_sql(sql, DB)["error_code"], "sql_policy")

    def test_only_normal_sql_errors_retain_feedback(self):
        sql = "SELECT unknown_field FROM Track"
        result = execute_sql(sql, DB)
        self.assertEqual(result["error_code"], "sql_execution")
        self.assertIn("no such column", result["error"])
        self.assertEqual(result["sql"], sql)

    def test_resource_cap_is_not_row_truncation(self):
        sql = "SELECT Name FROM Track ORDER BY TrackId LIMIT 3"
        for cap, count, truncated in ((2, 2, True), (3, 3, False), (4, 3, False)):
            result = execute_sql(sql, DB, cap)
            self.assertEqual((result["row_count"], result["truncated"]), (count, truncated))
        oversized = execute_sql(sql, DB, max_bytes=70)
        self.assertEqual(oversized["error_code"], "sql_resource")
        self.assertEqual((oversized["rows"], oversized["sql"]), ([], ""))
        os.environ["ASKDATA_SQL_MAX_ROWS"] = "1"
        self.assertEqual(execute_sql(sql, DB)["row_count"], 1)
        for opts in ({"timeout_seconds": float("nan")}, {"timeout_seconds": -1},
                     {"max_rows": 0}, {"max_rows": -1}, {"max_bytes": 0}):
            with self.subTest(options=opts):
                self.assertEqual(execute_sql(sql, DB, **opts)["error_code"], "sql_policy")

    def test_unsupported_json_types_cannot_reach_model(self):
        for sql in ("SELECT CAST('abc' AS BLOB)", "SELECT 1e999"):
            result = execute_sql(sql, DB)
            self.assertEqual(result["error_code"], "sql_policy")
            json.dumps(result, allow_nan=False)

    def test_request_cancellation_propagates(self):
        with use_context(RunContext(timeout_s=0)), self.assertRaises(RunStopped):
            execute_sql("SELECT 1", DB)
        sql = "SELECT COUNT(*) FROM Track a CROSS JOIN Track b CROSS JOIN Track c"
        with use_context(RunContext(timeout_s=0.03)), self.assertRaisesRegex(RunStopped, "deadline"):
            execute_sql(sql, DB, timeout_seconds=5)
        self.assertTrue(execute_sql("SELECT 1", DB)["success"])

    def test_offline_comparison(self):
        report = run()
        self.assertTrue(all(report["resources"].values()))
        self.assertFalse(report["accepted"]["restricted"]["two_selects"]["legacy_keywords_sqlite_ro"])
        self.assertTrue(report["accepted"]["restricted"]["two_selects"]["legacy_keywords"])
        self.assertTrue(report["accepted"]["restricted"]["predicate"]["ast_table_policy"])
        self.assertFalse(report["accepted"]["restricted"]["predicate"]["full_sqlite_authorizer"])


if __name__ == "__main__":
    unittest.main()
