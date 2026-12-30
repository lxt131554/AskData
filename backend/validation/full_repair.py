"""Run one bounded Text-to-SQL request. Only successful executions enter the judge."""
import os
import sys
import json
import time
from contextlib import contextmanager
from collections import Counter

if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from backend.core.runtime import RunContext, RunStopped, use_context
from backend.retrieval.search import retrieve as _retrieve
from backend.cot.cot_generator import generate_cot, InvalidPlan, PlanOutsideSchema
from backend.cot.schema_graph import build_schema_graph, format_schema_graph, SchemaBudgetExceeded
from backend.validation.repair_pipeline import run_sql_with_retry, fingerprint
from backend.validation.result_validator import validate_result, InvalidVerdict
from backend.summary.summarizer import summarize_result, table_answer
from backend.validation.constraints import check_result
from backend.sql.policy import SQLPolicyError

MAX_REPAIR_ROUNDS = 2


def valid_result(result):
    columns, rows = result.get("columns"), result.get("rows")
    return (result.get("success") is True and not result.get("error")
            and not result.get("error_code") and isinstance(columns, list) and bool(columns)
            and all(isinstance(c, str) for c in columns)
            and isinstance(rows, list) and result.get("row_count") == len(rows)
            and isinstance(result.get("truncated"), bool)
            and all(isinstance(row, (list, tuple)) and len(row) == len(columns) for row in rows))


def run_with_validation(query, max_rounds=MAX_REPAIR_ROUNDS, verbose=True, *, context=None, request=None):
    if max_rounds < 0:
        raise ValueError("max_rounds must be nonnegative")
    ctx = context or RunContext(max_calls=int(os.getenv("ASKDATA_MAX_CALLS", "12")),
                                max_tokens=int(os.getenv("ASKDATA_MAX_TOKENS", "32000")),
                                timeout_s=float(os.getenv("ASKDATA_TIMEOUT_S", "90")))
    trace, history, failed = [], [], set()
    hits = plan = hint = feedback = None
    level = round_no = 0
    cfg = request.settings if request else None
    can_widen = cfg.widen if cfg else os.getenv("ASKDATA_PLAN_WIDEN") == "1"

    @contextmanager
    def stage(name):
        ctx.check()
        start = time.monotonic()
        event = {"stage": name, "round": round_no}
        trace.append(event)
        try:
            yield event
            ctx.check()
        finally:
            event["ms"] = round((time.monotonic() - start) * 1000, 2)
            if verbose:
                print(event)

    def finish(reason, **payload):
        metrics = ctx.snapshot()
        metrics["stages"] = dict(Counter(e["stage"] for e in trace))
        metrics["sql_generations"] = sum(e.get("attempts", 0) for e in trace)
        return {"success": reason == "success", "analysis": None, "rounds_used": round_no,
                "repair_history": history, "exit_reason": reason,
                "metrics": metrics, "trace": trace, **payload}

    def retrieve(reason):
        with stage("retrieval") as event:
            if reason:
                event["trigger"] = reason
            if request:
                batch, graph = request.retrieve(query, level, event)
            else:
                batch = _retrieve(query, level=level, stats=event)
                graph = build_schema_graph(batch)
            text = format_schema_graph(graph)
            event.update(bridge_tables=graph["bridge_tables"], schema_bytes=graph["schema_bytes"])
            return (batch if graph["tables"] else None), text

    with use_context(ctx):
        try:
            if request and request.ambiguous(query):
                return finish("clarify")
            for round_no in range(max_rounds + 1):
                if hits is None:
                    hits, schema = retrieve("judge_schema" if round_no else None)
                    if hits is None:
                        return finish("no_candidates")
                if cfg and not cfg.planning:
                    plan = {"original_question": query}
                if plan is None:
                    for attempt in range(2):
                        try:
                            with stage("planner") as event:
                                if request:
                                    event["trigger"] = "invalid_plan" if attempt else ("replan" if round_no else "strategy")
                                plan = generate_cot(query, hits, repair_hint=hint,
                                                    **(request.plan_options() if request else {}))
                            break
                        except InvalidPlan as exc:
                            if attempt:
                                return finish("invalid_plan")
                            hint = str(exc)
                            if can_widen and isinstance(exc, PlanOutsideSchema) and level < 2:
                                # One local expansion per request. Never pass guessed names to retrieval,
                                # relax the allowlist, or add another model attempt.
                                can_widen = False
                                level += 1
                                hits, schema = retrieve("plan_outside_schema")
                                if hits is None:
                                    return finish("no_candidates")
                    hint = None
                with stage("sql") as event:
                    if request and hasattr(request,"current_attempts"):
                        request.current_attempts = event["candidates"] = []
                    result = run_sql_with_retry(plan, hits, error_feedback=feedback, failed_sql=failed,
                                                **({"request": request} if request else {}))
                    if request:
                        event["candidates"] = result.get("attempts", [])
                        if feedback:
                            event["trigger"] = "judge_feedback"
                    event["attempts"] = len(result.get("attempts", []))
                    event["outcomes"] = [a.get("error_code") or "executed" for a in result.get("attempts", [])]
                    event["truncated"] = bool(result.get("truncated"))
                feedback = None
                if not result.get("success"):
                    return finish(result.get("error_code") or "sql_execution")
                if not valid_result(result):
                    return finish("invalid_result")
                checks = None
                if request or os.getenv("ASKDATA_RESULT_CHECKS", "1") == "1":
                    checks = check_result(query, result["sql"], result, plan=plan)
                    event["result_checks"] = checks
                    if checks["action"] == "reject":
                        reason = "incomplete_result" if "truncated" in checks["reasons"] else "output_conflict"
                        return finish(reason, checks=checks)
                if cfg and not cfg.judge:
                    with stage("summarizer"):
                        analysis = table_answer(result, preview=checks["action"] == "preview")
                    return finish("success", analysis=analysis, result=result, cot=plan, checks=checks)
                judge_plan = plan
                if checks and checks["warnings"]:
                    judge_plan = {**plan, "review_warnings": checks["warnings"]}
                for attempt in range(2):
                    try:
                        with stage("validator") as event:
                            if request:
                                event["trigger"] = "invalid_verdict" if attempt else "strategy"
                                event["evidence"] = cfg.evidence
                            verdict = validate_result(query=query, schema_text=schema, cot=judge_plan,
                                                      sql=result["sql"], execution_result=result,
                                                      repair_history=history,
                                                      **(request.judge_options() if request else {}))
                            if request:
                                event["decision"] = verdict
                        break
                    except InvalidVerdict:
                        if attempt:
                            return finish("uncertain" if request else "invalid_verdict")
                if verdict["verdict"] == "uncertain":
                    return finish("uncertain")
                if verdict["verdict"] == "pass":
                    with stage("summarizer"):
                        if request:
                            analysis = table_answer(result, preview=checks["action"] == "preview")
                        elif checks and checks["action"] == "preview":
                            analysis = table_answer(result, preview=True)
                        else:
                            analysis = summarize_result(query=query, sql=result["sql"], execution_result=result)
                    return finish("success", analysis=analysis, judge_reason=verdict["reason"],
                                  result=result, cot=plan, checks=checks)
                failed.add(fingerprint(result["sql"]))
                module = verdict["callback_module"]
                history.append({"round": round_no, "error_stage": verdict["error_stage"],
                                "problem": verdict["problem"], "callback_module": module})
                if module == "schema_retrieval":
                    hits = plan = None
                    level += 1
                elif module == "cot_generation":
                    plan, hint = None, verdict["suggestion"]
                else:
                    feedback = {"sql": result["sql"], "error": "Validator feedback: " + verdict["suggestion"]}
            return finish("rounds_exhausted")
        except RunStopped as exc:
            return finish(str(exc))
        except SQLPolicyError:
            return finish("sql_policy")
        except SchemaBudgetExceeded:
            return finish("schema_budget")
        except Exception as exc:
            # Do not expose provider bodies, credentials, prompts or local paths.
            if trace:
                trace[-1]["exception_type"] = type(exc).__name__
            return finish("retrieval_error" if trace and trace[-1]["stage"] == "retrieval" else "model_error")


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "How many tracks are there?"
    print(json.dumps(run_with_validation(question), ensure_ascii=False, indent=2))
