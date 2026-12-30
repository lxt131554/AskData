"""Serial P0 inference only. Input is a question string, with no access to labels."""
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from time import perf_counter
from unittest.mock import patch
from functools import lru_cache
import httpx
from langchain_core.messages import AIMessage

from backend.core import llm
from backend.core.runtime import RunContext, RunStopped
from backend.cot import cot_generator as plan
from backend.cot.schema_graph import build_schema_graph, format_schema_graph
from backend.retrieval.search import retrieve, extract_keywords
from backend.retrieval import hybrid_retriever as hybrid
from backend.schema.parser import parse_db
from backend.sql import sql_generator as coder
from backend.sql.sql_executor import execute_sql
from backend.sql.policy import SQLPolicyError
from backend.summary import summarizer
from backend.validation import result_validator as judge, repair_pipeline as repair, full_repair as flow
from evaluation.generate import PROMPT
from phase2.original import run_original

CAPS = dict(coder=320, planner=512, validator=384, summarizer=256)
BUDGET = dict(max_calls=12, max_tokens=32000, timeout_s=90)
TIMEOUT = 60
BATCH = 128


@lru_cache(maxsize=1)
def loopback():
    return httpx.Client(base_url=f"http://127.0.0.1:{llm._local_port()}",
                        trust_env=False, follow_redirects=False)


class Local:
    """Ollama native chat exposes num_batch, unlike the default SDK transport."""
    def __init__(self, model):
        self.model = model

    def invoke(self, input, config=None, **kwargs):
        if isinstance(input, str):
            messages = [dict(role="user", content=input)]
        else:
            roles = {"human":"user", "ai":"assistant", "system":"system"}
            messages = [dict(role=roles[m.type], content=m.content) for m in input.to_messages()]
        payload = dict(model=self.model, messages=messages, stream=False, keep_alive="30m",
                       options=dict(num_ctx=4096, num_batch=BATCH, temperature=0, seed=42,
                                    num_predict=kwargs["extra_body"]["max_tokens"]))
        if "response_format" in kwargs:
            payload["format"] = kwargs["response_format"]["json_schema"]["schema"]
        r = loopback().post("/api/chat", json=payload, timeout=kwargs["timeout"])
        r.raise_for_status()
        data = r.json()
        i, o = data.get("prompt_eval_count"), data.get("eval_count")
        usage = None if i is None or o is None else dict(input_tokens=i, output_tokens=o, total_tokens=i+o)
        return AIMessage(content=data["message"]["content"], usage_metadata=usage,
                         response_metadata=dict(model_name=data["model"], finish_reason=data.get("done_reason"),
                             prefill_ns=data.get("prompt_eval_duration"), decode_ns=data.get("eval_duration")))


def elapsed(t):
    return round(1000 * (perf_counter()-t), 3)


def candidates(q, group, index):
    if group == "A":
        return parse_db()
    if group == "B":
        words = extract_keywords(q)
        hits = hybrid.keyword_search(words, hybrid.get_recall_top_k(len(words)), index=index.bm25)
        return hybrid.rrf_fusion(hits, [])[:hybrid.get_rerank_top_k(len(words))]
    return retrieve(q, index=index, rerank=group != "C")


class Observe:
    def __init__(self, role, runner, target, temp):
        self.role = role
        self.run = runner
        self.client = Local(target[1]) if target[0]=="local" else llm._client(target, temp)

    def invoke(self, input, config=None, **kwargs):
        run = self.run
        prompt = input.to_string() if hasattr(input, "to_string") else str(input)
        if run.target[0] == "local":
            kwargs["seed"] = 42
        call = dict(role=self.role, input_tokens=None, output_tokens=None,
                    prompt_sha=sha256(prompt.encode()).hexdigest(), prompt_bytes=len(prompt.encode()),
                    limit=kwargs.get("max_tokens") or kwargs["extra_body"]["max_tokens"],
                    timeout_s=round(kwargs["timeout"], 3))
        if run.target[0] == "dashscope":
            run.reserve(call)
        else:
            run.reserve()
        run.calls.append(call)
        t = perf_counter()
        try:
            reply = self.client.invoke(input, config=config, **kwargs)
            meta, usage = reply.response_metadata or {}, reply.usage_metadata or {}
            call.update(input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
                        finish=meta.get("finish_reason"), model=meta.get("model_name"),
                        fingerprint=meta.get("system_fingerprint"), content=reply.content,
                        prefill_ns=meta.get("prefill_ns"), decode_ns=meta.get("decode_ns"))
            if run.target[0] == "dashscope":
                call.update(request_id=meta.get("id") or getattr(reply, "id", None),
                            cached_tokens=(usage.get("input_token_details") or {}).get("cache_read"),
                            reasoning_tokens=(usage.get("output_token_details") or {}).get("reasoning"),
                            http_status=200)
            if self.role == "coder":
                run.attempts.append(dict(sql="", executed=False, error="not_executed",
                                         truncated=False, verdict=None, call=len(run.calls)))
            return reply
        except Exception as e:
            call.update(error=type(e).__name__, http_status=getattr(e, "status_code", None)
                        or getattr(getattr(e, "response", None), "status_code", None))
            if run.target[0] == "dashscope":
                call["request_id"] = getattr(e, "request_id", None)
                code = getattr(e, "code", None)
                if isinstance(code, str) and code.replace("_","").replace(".","").isalnum() and len(code)<48:
                    call["error_code"] = code
            raise
        finally:
            call["ms"] = elapsed(t)
            if run.target[0] == "dashscope":
                run.reserve.settle(call)


class WithoutCircuit:
    def permit(self):
        return nullcontext()


class Request:
    def __init__(self, target, group, index, reserve):
        self.target, self.group, self.index, self.reserve = target, group, index, reserve
        self.schemas, self.calls, self.attempts = [], [], []

    def model(self, role="planner", temperature=0):
        managed = self.group == "H"
        return llm.ManagedModel(role, self.target, None, llm.Policy(TIMEOUT, int(managed), CAPS[role]),
            temperature=0, client_factory=lambda target, temp: Observe(role, self, target, temp),
            circuit_factory=None if managed else lambda target: WithoutCircuit())

    def schema(self, graph):
        schema = format_schema_graph(graph)
        self.schemas.append(dict(tables=[t["table_name"] for t in graph["tables"]],
            bridge=graph.get("bridge_tables", []), bytes=len(schema.encode()),
            sha=sha256(schema.encode()).hexdigest()))
        return graph

    def execute(self, sql, *args, **kwargs):
        a = self.attempts[-1]
        a["sql"] = sql
        result = execute_sql(sql)
        a.update(executed=result["success"], error=result.get("error_code"),
                 message=result.get("error"), truncated=bool(result.get("truncated")),
                 row_count=result.get("row_count"))
        return result

    def verdict(self, v):
        if self.attempts:
            self.attempts[-1].update(verdict=v.get("verdict"), callback=v.get("callback_module"))
        return v

    def agent(self, q, stack):
        if self.group == "O":
            return run_original(q, self.index, self.model, self.execute, self.schema, self.verdict)
        stack.enter_context(patch.object(flow, "build_schema_graph",
                                         lambda hits: self.schema(build_schema_graph(hits))))
        stack.enter_context(patch.object(flow, "validate_result",
                                         lambda **kw: self.verdict(judge.validate_result(**kw))))
        stack.enter_context(patch.object(repair, "execute_sql", self.execute))
        if self.group == "G":
            # Isolate staged repair. Keep stage limits but remove the cross-attempt
            # duplicate guard. The shared read-only SQL policy always remains active.
            for module in (flow, repair):
                stack.enter_context(patch.object(module, "fingerprint", lambda sql: object()))
            ctx = RunContext(max_calls=32, max_tokens=200000, timeout_s=1800)
        else:
            ctx = RunContext(**BUDGET)
        return flow.run_with_validation(q, verbose=False, context=ctx)

    def pipeline(self, q):
        with ExitStack() as stack:
            for module in (plan, coder, judge, summarizer):
                stack.enter_context(patch.object(module, "get_llm", self.model))
            if self.group in "GHO":
                return self.agent(q, stack)
            hits = candidates(q, self.group, self.index)
            graph = self.schema(build_schema_graph(hits, expand=self.group in "EF"))
            if self.group == "F":
                if not graph["tables"]:
                    return dict(success=False, exit_reason="no_candidates")
                sql = coder.generate_sql(plan.generate_cot(q, hits), hits)
            else:
                prompt = PROMPT.format(schema=format_schema_graph(graph), question=q)
                sql = coder._clean_sql(self.model("coder").invoke(prompt).content)
            result = self.execute(sql)
            return dict(success=result["success"], exit_reason=result.get("error_code") or "success")

    def measure(self, q):
        start = perf_counter()
        try:
            outcome = self.pipeline(q)
            success = bool(outcome.get("success"))
            reason = outcome.get("exit_reason") or ("success" if success else "original_rejected")
            extra = {k: outcome[k] for k in ("rounds_used", "trace", "metrics") if k in outcome}
        except Exception as e:
            success, extra = False, {"exception": type(e).__name__}
            reason = ("sql_policy" if isinstance(e, SQLPolicyError) else
                      "invalid_plan" if isinstance(e, plan.InvalidPlan) else
                      str(e) if isinstance(e, RunStopped) else type(e).__name__)
        if self.attempts and self.attempts[-1]["error"] == "not_executed":
            a = self.attempts[-1]
            a.update(error=reason, sql=self.calls[a["call"]-1]["content"])
        return dict(group=self.group, ms=elapsed(start), success=success, exit=reason,
                    schemas=self.schemas, calls=self.calls, attempts=self.attempts, **extra)

