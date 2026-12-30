"""All API tests use injected fixtures, without a running server, model or database."""
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from backend.main import SESSION, create_app
from backend.service import QueryService
from evaluation.load import run


def success():
    return {
        "success": True, "analysis": "sensitive answer", "rounds_used": 1,
        "result": {"success": True, "sql": "SELECT secret", "columns": ["secret"],
                   "rows": [["sensitive row"]], "row_count": 1, "truncated": True},
        "metrics": {"tokens": 100, "calls": 2, "elapsed_s": 0.5, "internal": "hidden"},
        "trace": [{"stage": "planner", "ms": 1.5, "prompt": "hidden"}],
        "repair_history": [{"round": 0, "problem": "hidden", "error_stage": "sql_execution",
                            "callback_module": "sql_generation"}],
    }


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.runner = Mock(return_value=success())
        self.service = QueryService(limit=1, ttl=20, max_sessions=2, history_size=2, clock=lambda: self.now)
        self.client = self.enter_client()

    def enter_client(self):
        client = TestClient(create_app(runner=self.runner, service=self.service))
        self.addCleanup(client.__exit__, None, None, None)
        return client.__enter__()

    def post(self, token=None, question="sensitive prompt"):
        return self.client.post("/query", json={"question": question}, headers={SESSION: token} if token else {})

    def history(self, token):
        return self.client.get("/session", headers={SESSION: token})

    def test_original_fields_and_safe_observability(self):
        response = self.post(question="    hello  ")
        self.runner.assert_called_once_with("hello", verbose=False)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["trace_id"], response.headers["X-Trace-Id"])
        self.assertEqual(data["exit_reason"], "success")
        self.assertEqual(data["sql"], "SELECT secret")
        self.assertEqual(data["rows"], [["sensitive row"]])
        self.assertEqual(data["repair_rounds"], 1)
        self.assertTrue(data["truncated"])
        self.assertEqual(data["row_count"], 1)
        self.assertEqual(data["metrics"]["calls"], 2)
        self.assertEqual(data["trace"], [{"stage": "planner", "ms": 1.5}])
        self.assertNotIn("hidden", response.text)
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})

    def test_rejected_inputs_never_reach_model(self):
        for body in ({}, {"question": 1}, {"question": None}, {"question": "\n  "},
                     {"question": "secret" * 500}, {"question": "secret", "sql": "secret"}):
            response = self.client.post("/query", json=body)
            self.assertEqual(response.status_code, 422)
            self.assertEqual(response.json()["exit_reason"], "invalid_request")
            self.assertNotIn("secret", response.text)
        self.runner.assert_not_called()
        self.assertEqual(self.client.get("/metrics").json()["completed"], 0)

    def test_failed_result_and_exception_do_not_leak_or_hold_slots(self):
        self.runner.side_effect = [
            {**success(), "success": False, "exit_reason": "call_budget"},
            {**success(), "success": False, "exit_reason": "hidden"},
            {**success(), "result": {"success": False, "error": "hidden"}},
            RuntimeError("hidden"),
            success(),
        ]
        expected = [("call_budget", 200), ("internal_error", 200), ("invalid_result", 200),
                    ("internal_error", 500)]
        for reason, code in expected:
            r = self.post()
            self.assertEqual(r.status_code, code)
            self.assertEqual(r.json()["exit_reason"], reason)
            self.assertFalse(r.json()["success"])
            self.assertIsNone(r.json()["sql"])
            self.assertFalse(r.json()["rows"])
            self.assertNotIn("hidden", r.text)
            self.assertNotIn("sensitive", r.text)
        self.assertTrue(self.post().json()["success"])
        metrics = self.client.get("/metrics").json()
        self.assertEqual((metrics["active"], metrics["completed"], metrics["peak"]), (0, 5, 1))

    def test_no_client_assigned_credentials_and_isolation(self):
        r1 = self.post("A" * 43)
        token = r1.headers[SESSION]
        self.assertNotEqual(token, "A" * 43)
        self.assertEqual(self.history("A" * 43).status_code, 404)
        other = self.post()
        self.assertNotEqual(other.headers[SESSION], token)
        r2, r3 = self.post(token), self.post(token)
        self.assertEqual(r2.headers[SESSION], token)
        page = self.history(token)
        events = page.json()["history"]
        self.assertEqual([item["trace_id"] for item in events], [r2.json()["trace_id"], r3.json()["trace_id"]])
        self.assertNotIn(other.json()["trace_id"], page.text)
        self.assertNotIn("sensitive", page.text)
        self.assertNotIn("secret", page.text)
        self.assertNotIn(token, page.text)
        self.assertEqual(self.client.delete("/session", headers={SESSION: token}).status_code, 204)
        self.assertEqual(self.history(token).status_code, 404)
        self.assertEqual(self.history(other.headers[SESSION]).status_code, 200)

    def test_ttl_and_bounded_eviction(self):
        first, second = self.post().headers[SESSION], self.post().headers[SESSION]
        self.now = 3
        self.post(first)
        self.now = 5
        third = self.post().headers[SESSION]
        self.assertEqual(self.history(second).status_code, 404)
        self.assertEqual(self.history(first).status_code, 200)
        self.assertEqual(self.history(third).status_code, 200)
        self.now = 23
        self.assertEqual(self.history(first).status_code, 404)
        self.assertEqual(self.history(third).status_code, 200)
        self.assertNotEqual(self.post(first).headers[SESSION], first)
        self.now = 50
        self.assertEqual(self.client.get("/metrics").json()["sessions"], 0)

    def test_cors_session_header(self):
        r = self.client.post("/query", json={"question": "test"}, headers={"Origin": "http://localhost:5173"})
        self.assertIn(SESSION, r.headers["access-control-expose-headers"])
        self.assertEqual(r.headers["cache-control"], "no-store")

    def test_overload_and_recovery(self):
        report = run()
        self.assertEqual(report["peak_active"], 4)
        self.assertEqual(report["http_429"], 20)
        self.assertEqual(report["recovery_accepted"], 4)
        self.assertEqual(report["active_after"], 0)
