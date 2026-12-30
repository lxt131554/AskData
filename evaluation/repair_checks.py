"""Offline, paired control-flow replay. Run python -m evaluation.repair_checks.

The fixtures are verbatim copies of the three pre-change validation files from
AskData-项目深度学习课程/AskData-main/backend/validation. Only their control
loops and verdict parsers are compared. Both arms use today's read-only executor,
the same Chinook data and the same scripted model replies. No LLM is called.
"""

import hashlib
import importlib.util
import json
import sys
from collections import Counter
from contextlib import ExitStack
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest.mock import patch

from backend.cot import schema_graph
from backend.schema.parser import parse_db
from backend.sql.sql_executor import execute_sql
from backend.validation import full_repair, repair_pipeline, result_validator
from evaluation.common import DB_HASH

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "chinook.db"
BASELINE = ROOT / "evaluation" / "baseline"
BASELINE_SHA256 = {
    "full_repair": "54d3dff7ee0accb524b063749df94d01e655f94ad2b51626c250ce31be4df216",
    "repair_pipeline": "035be7121257afe38677c30ece5923b78e53a1b5b52dd5e5aebc5fe5140fcae6",
    "result_validator": "998ae427be142bd550caf1419057a2c131105ba3be69ca780ba381a0851abb7a",
}
QUESTION = "How many customers are in the database?"
CORRECT = "SELECT COUNT(*) AS total FROM Customer"
WRONG = CORRECT + " WHERE CustomerId > 1"
ERRORS = tuple(f"SELECT COUNT(unknown{i}) AS total FROM Customer" for i in range(9))

PASS = '{"verdict":"pass","reason":"The total is correct."}'
FAIL = json.dumps({
    "verdict": "fail", "error_stage": "SQL generation", "callback_module": "sql_generation",
    "problem": "The requested count is missing.", "suggestion": "Count all Customer rows.",
})
MALFORMED = "{not valid JSON"
# Each stage advances independently. When a script ends, repeat its last reply.
# Counterexamples intentionally include cases where either policy can do worse.
SCENARIOS = {
    "clean": ((CORRECT,), (PASS,)),
    "fix_second_attempt": ((ERRORS[0], CORRECT), (PASS,)),
    "execution_failure_false_pass": (ERRORS, (PASS,)),
    "repeated_execution_error": (ERRORS[:1], (FAIL,)),
    "distinct_execution_errors": (ERRORS, (FAIL,)),
    "late_fix_fourth_attempt": ((*ERRORS[:3], CORRECT), (FAIL, PASS)),
    "semantic_fix": ((WRONG, CORRECT), (FAIL, PASS)),
    "repeated_semantic_error": ((WRONG,), (FAIL,)),
    "semantic_false_pass": ((WRONG,), (PASS,)),
    "invalid_judge_once": ((CORRECT,), (MALFORMED, PASS)),
    "invalid_judge_always": ((CORRECT,), (MALFORMED,)),
    "incomplete_pass": ((CORRECT,), ('{"verdict":"pass"}',)),
}


def _legacy(name):
    path = BASELINE / f"{name}.py.txt"
    source = path.read_text(encoding="utf-8").encode("utf-8")  # normalize line endings
    if hashlib.sha256(source).hexdigest() != BASELINE_SHA256[name]:
        raise RuntimeError(f"Changed baseline fixture: {path.name}")
    loader = SourceFileLoader(f"_askdata_original_{name}", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    original = sys.path[:]
    try:
        # Avoid generating .pyc in the frozen fixture directory. The legacy
        # source prepends its own root to sys.path, so restore it even on error.
        code = loader.source_to_code(source, str(path))
        exec(code, module.__dict__)
    finally:
        sys.path[:] = original
    return module


def _execute(sql):
    result = execute_sql(sql, DB, allowlist={"Customer": ["*"]},
                         max_rows=10, max_bytes=8192, timeout_seconds=5)
    if result["error_code"] not in (None, "sql_execution"):
        raise RuntimeError(f"Unexpected SQL fixture failure: {result['error_code']}")
    return result


def _replay(modules, scenario, reference):
    loop, repair, validator = modules
    sql_script, judge_script = scenario
    counts = Counter(retrievals=0, plans=0, generations=0, executions=0, execution_errors=0,
                     judgements=0, judges_on_failed_sql=0, summaries=0, summaries_on_failed_sql=0)

    def scripted(script, counter):
        index = min(counts[counter], len(script) - 1)
        counts[counter] += 1
        return script[index]

    def retrieve(*args, **kwargs):
        counts["retrievals"] += 1
        return [{"table_name": "Customer", "field_name": "CustomerId", "field_id": "fixture"}]

    def plan(*args, **kwargs):
        counts["plans"] += 1
        return {"database": "chinook", "objects": ["Customer.CustomerId"],
                "instruction": "Count every customer.", "output": "One total."}

    def generate(*args, **kwargs):
        return scripted(sql_script, "generations")

    def execute(sql, *args, **kwargs):
        counts["executions"] += 1
        result = _execute(sql)
        counts["execution_errors"] += int(not result["success"])
        return result

    def judge(*args, **kwargs):
        result = kwargs["execution_result"] if "execution_result" in kwargs else args[4]
        counts["judges_on_failed_sql"] += int(not result["success"])
        return validator._parse_validation(scripted(judge_script, "judgements"))

    def summarize(*args, **kwargs):
        result = kwargs["execution_result"] if "execution_result" in kwargs else args[2]
        counts["summaries"] += 1
        counts["summaries_on_failed_sql"] += int(not result["success"])
        return "scripted summary"

    with ExitStack() as stack:
        # The original module's normal import resolves to today's backend.
        # Rebind the local retry loop explicitly to the matching implementation.
        for module, name, value in (
            (loop, "run_sql_with_retry", repair.run_sql_with_retry),
            (loop, "_retrieve", retrieve), (loop, "generate_cot", plan),
            (loop, "validate_result", judge), (loop, "summarize_result", summarize),
            (repair, "generate_sql", generate), (repair, "execute_sql", execute),
        ):
            stack.enter_context(patch.object(module, name, value))
        answer = loop.run_with_validation(QUESTION, verbose=False)

    result = answer.get("result") or {}
    accepted = bool(answer["success"])
    executed = bool(result.get("success"))
    correct = accepted and executed and result["rows"] == reference
    counts["stage_calls"] = sum(counts[k] for k in ("plans", "generations", "judgements", "summaries"))
    counts["model_stages"] = counts["stage_calls"] - counts["summaries_on_failed_sql"]
    return {
        "accepted": accepted, "correct_answer": correct,
        "accepted_failed_sql": accepted and not executed,
        "accepted_wrong_rows": accepted and executed and not correct,
        "exit_reason": answer.get("exit_reason", "accepted" if accepted else "round_limit"),
        **counts,
    }


def run():
    if hashlib.sha256(DB.read_bytes()).hexdigest() != DB_HASH:
        raise ValueError("Expected the original data/chinook.db")
    reference = _execute(CORRECT)["rows"]
    if not reference or reference == _execute(WRONG)["rows"]:
        raise RuntimeError("Chinook fixture needs a non-empty Customer table containing CustomerId 1")
    variants = {}
    fields = parse_db(db_path=str(DB), db_name="chinook")
    with patch.object(schema_graph, "parse_db", return_value=fields):
        for name, modules in (("original", tuple(_legacy(n) for n in BASELINE_SHA256)),
                              ("guarded", (full_repair, repair_pipeline, result_validator))):
            scenarios = {label: _replay(modules, script, reference) for label, script in SCENARIOS.items()}
            total = Counter(requests=len(scenarios))
            for row in scenarios.values():
                total.update({key: int(value) for key, value in row.items() if key != "exit_reason"})
            variants[name] = {"total": dict(total), "scenarios": scenarios}
    return {
        "scope": "Paired scripted control-flow replay on a single customer-count question. "
                 "No live models, no measurement of general SQL accuracy, latency or token cost.",
        "protocol": "Real original/current loops and verdict parsers, shared read-only SQLite executor. "
                    "Scripted retrieval, plan, SQL, judge text and summary. Each stage repeats its final reply.",
        "metrics": {
            "stage_calls": "Plan + SQL generation + verdict + summary function entries, not provider calls. "
                           "The original summarizer short-circuits failed SQL without a model.",
            "model_stages": "Scripted logical model stages, excluding short-circuited summaries.",
            "executions": "SQL executor calls excluding reference queries and schema introspection.",
            "correct_answer": "Pipeline accepted and returned the same rows as the gold count.",
            "accepted_failed_sql": "Pipeline reported success despite a failed SQL execution.",
            "accepted_wrong_rows": "Pipeline accepted executable SQL with an incorrect customer count.",
        },
        "question": QUESTION, "gold_sql": CORRECT, "gold_rows": reference,
        "baseline_sha256": BASELINE_SHA256, "db_sha256": DB_HASH,
        "variants": variants,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=True))
