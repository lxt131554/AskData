"""Regression checks on production control loops with scripted model outputs."""

import json
import sys
import unittest

from backend.validation import full_repair, repair_pipeline
from evaluation.repair_checks import SCENARIOS, run


class RepairReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = (sys.path[:], full_repair.generate_cot, repair_pipeline.execute_sql)
        cls.report = run()
        cls.original = cls.report["variants"]["original"]["scenarios"]
        cls.guarded = cls.report["variants"]["guarded"]["scenarios"]

    def test_replay_is_self_contained(self):
        self.assertEqual(self.saved, (sys.path, full_repair.generate_cot, repair_pipeline.execute_sql))
        self.assertEqual(self.report["gold_rows"], [[59]])
        self.assertEqual(set(self.original), set(SCENARIOS))
        self.assertEqual(set(self.original), set(self.guarded))
        self.assertEqual(json.loads(json.dumps(self.report)), self.report)

    def test_failure_never_reaches_judge(self):
        label = "execution_failure_false_pass"
        self.assertTrue(self.original[label]["accepted_failed_sql"])
        self.assertFalse(self.guarded[label]["accepted"])
        for row in self.guarded.values():
            self.assertEqual(row["judges_on_failed_sql"], 0)
            self.assertEqual(row["summaries_on_failed_sql"], 0)

    def test_same_sql_stops_before_second_execution(self):
        old, new = self.original["repeated_execution_error"], self.guarded["repeated_execution_error"]
        self.assertEqual((old["executions"], old["judgements"]), (9, 3))
        self.assertEqual((new["generations"], new["executions"]), (2, 1))
        self.assertEqual(new["exit_reason"], "repeated_sql")

    def test_distinct_failed_queries_capped(self):
        label = "distinct_execution_errors"
        self.assertEqual(self.original[label]["executions"], 9)
        self.assertEqual(self.guarded[label]["executions"], 3)

    def test_malformed_judgement_retries_only_the_judge(self):
        transient = "invalid_judge_once"
        self.assertEqual(self.original[transient]["executions"], 2)
        self.assertEqual(self.guarded[transient]["executions"], 1)
        self.assertEqual(self.guarded[transient]["judgements"], 2)
        for label in ("invalid_judge_always", "incomplete_pass"):
            row = self.guarded[label]
            self.assertEqual((row["executions"], row["judgements"]), (1, 2))
            self.assertEqual(row["exit_reason"], "invalid_verdict")
            self.assertFalse(row["accepted"])

    def test_happy_path_and_early_repairs_are_preserved(self):
        for label in ("clean", "fix_second_attempt", "semantic_fix", "invalid_judge_once"):
            with self.subTest(label=label):
                self.assertTrue(self.original[label]["correct_answer"])
                self.assertTrue(self.guarded[label]["correct_answer"])

    def test_limits_and_semantic_false_positive_remain_visible(self):
        # A tighter loop sacrifices some late recoveries. Execution alone
        # cannot catch errors in the semantics of a successful SQL query.
        self.assertTrue(self.original["late_fix_fourth_attempt"]["correct_answer"])
        self.assertFalse(self.guarded["late_fix_fourth_attempt"]["accepted"])
        for arm in (self.original, self.guarded):
            self.assertTrue(arm["semantic_false_pass"]["accepted_wrong_rows"])


if __name__ == "__main__":
    unittest.main()
