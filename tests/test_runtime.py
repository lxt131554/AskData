"""Offline tests for request budgets, retries, routing and circuit state."""

import asyncio
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.prompts import ChatPromptTemplate

from backend.core import llm
from backend.core.runtime import RunContext, RunStopped, current_context, use_context
from evaluation.faults import HTTPFailure, run


PRIMARY = ("openai", "mock")
BACKUP = ("deepseek", "mock-alt")


class ReplyQueue:
    def __init__(self, *outputs):
        self.calls = []
        self.outputs = list(outputs)

    def invoke(self, prompt, **options):
        self.calls.append(options)
        response = self.outputs.pop(0)
        if isinstance(response, BaseException):
            raise response
        if callable(response):
            return response()
        return response

    async def ainvoke(self, prompt, **options):
        await asyncio.sleep(0)
        return self.invoke(prompt, **options)


def reply(total=10):
    return SimpleNamespace(content="ok", usage_metadata={"total_tokens": total})


def model(primary, backup=None, retries=1, timeout=5):
    clients = {PRIMARY: primary, BACKUP: backup}
    circuits = {target: llm.CircuitBreaker() for target in clients}
    return llm.ManagedModel(
        "planner", PRIMARY, BACKUP if backup else None,
        llm.Policy(timeout, retries, 1024, backoff_s=0),
        client_factory=lambda target, temp: clients[target],
        circuit_factory=circuits.__getitem__,
    )


class BudgetTests(unittest.TestCase):
    def test_context_restoration(self):
        self.assertIsNone(current_context())
        with use_context(RunContext()) as first:
            with self.assertRaises(ValueError), use_context(RunContext()) as nested:
                self.assertIs(current_context(), nested)
                raise ValueError("fixture")
            self.assertIs(current_context(), first)
        self.assertIsNone(current_context())

    def test_last_success_is_usable(self):
        client = ReplyQueue(reply())
        with use_context(RunContext(max_calls=1)) as ctx:
            self.assertEqual(model(client).invoke("q").content, "ok")
            ctx.check()
            with self.assertRaisesRegex(RunStopped, "call_budget"):
                model(client).invoke("q")
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(ctx.snapshot()["calls_by_role"], {"planner": 1})

    def test_retry_and_backup_share_budget(self):
        primary, backup = ReplyQueue(TimeoutError(), HTTPFailure(503)), ReplyQueue(reply())
        with use_context(RunContext(max_calls=2)) as ctx:
            with self.assertRaisesRegex(RunStopped, "call_budget"):
                model(primary, backup).invoke("q")
        self.assertEqual((ctx.calls, ctx.retries, ctx.fallbacks, ctx.failures), (2, 1, 0, 2))
        self.assertEqual(len(backup.calls), 0)
        self.assertEqual(ctx.tokens, ctx.estimated_tokens)

    def test_token_limit_before_and_after(self):
        client = ReplyQueue(reply(500))
        with use_context(RunContext(max_tokens=3)) as too_small:
            with self.assertRaisesRegex(RunStopped, "token_budget"):
                model(client).invoke("q")
        self.assertEqual(too_small.calls, 0)
        with use_context(RunContext(max_tokens=50)) as ctx:
            with self.assertRaisesRegex(RunStopped, "token_budget"):
                model(client).invoke("q")
        self.assertEqual(ctx.tokens, 500)
        self.assertEqual(client.calls[0]["max_tokens"], 33)
        self.assertEqual(ctx.estimated_tokens, 0)

    def test_usage_and_missing_usage_are_distinguished(self):
        client = ReplyQueue(SimpleNamespace(content="ok", response_metadata={"token_usage": {"total_tokens": 12}}),
                            SimpleNamespace(content="ok"))
        with use_context(RunContext()) as ctx:
            model(client).invoke("first")
            model(client).invoke("second")
        self.assertEqual(ctx.tokens - ctx.estimated_tokens, 12)
        self.assertGreater(ctx.estimated_tokens, 0)
        self.assertNotIn("first", json.dumps(ctx.snapshot()))

    def test_deadline_before_dispatch_and_after_response(self):
        now = [0]
        def delayed():
            now[0] = 3
            return reply()

        primary, backup = ReplyQueue(delayed), ReplyQueue(reply())
        with use_context(RunContext(timeout_s=0)) as expired:
            with self.assertRaisesRegex(RunStopped, "deadline"):
                model(primary, backup).invoke("q")
        self.assertEqual(expired.calls, 0)
        with use_context(RunContext(timeout_s=2, clock=lambda: now[0])) as ctx:
            with self.assertRaisesRegex(RunStopped, "deadline"):
                model(primary, backup).invoke("q")
        self.assertEqual(primary.calls[0]["timeout"], 2)
        self.assertEqual((ctx.calls, ctx.tokens, ctx.remaining()), (1, 10, 0))

    def test_concurrent_reservation_cannot_double_spend(self):
        ctx = RunContext(max_calls=5, max_tokens=120)
        def attempt(_):
            try:
                return ctx.reserve("coder", "q", 40)
            except RunStopped:
                return None
        with ThreadPoolExecutor(max_workers=5) as pool:
            reservations = [r for r in pool.map(attempt, range(5)) if r]
        self.assertEqual(len(reservations), 2)
        self.assertEqual(ctx.calls, 2)
        self.assertEqual(ctx.stop_reason, "token_budget")


class ModelTests(unittest.TestCase):
    def test_role_settings(self):
        env = {"ASKDATA_CODER_TIMEOUT_S": "9", "ASKDATA_CODER_RETRIES": "2"}
        with patch.dict(os.environ, env, clear=True):
            policy = llm.Policy.for_role("coder")
            self.assertEqual((policy.timeout_s, policy.retries), (9, 2))
            self.assertEqual(llm.Policy.for_role("planner").timeout_s, 25)

    def test_explicit_runtime_fallback_only(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(llm, "PROVIDER_FALLBACK", "deepseek:backup"), \
                patch.dict(llm.PROVIDERS["openai"], api_key="fake"), \
                patch.dict(llm.PROVIDERS["deepseek"], api_key="fake"):
            self.assertIsNone(llm.get_llm("planner").fallback)
            with patch.dict(os.environ, ASKDATA_PLANNER_FALLBACK="deepseek:alt"):
                self.assertEqual(llm.get_llm("planner").fallback, ("deepseek", "alt"))
                self.assertIsNone(llm.get_llm("validator").fallback)
            with patch.dict(llm.PROVIDERS["openai"], api_key=None):
                self.assertEqual(llm.resolve_role("planner"), ("deepseek", "backup"))
                with patch.object(llm, "PROVIDER_FALLBACK", None):
                    with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                        llm.get_llm("planner")

    def test_unauthorized_and_non_transient_errors_do_not_switch(self):
        for exc in (HTTPFailure(400), HTTPFailure(401), HTTPFailure(403), ValueError("parse")):
            with self.subTest(exc=exc), use_context(RunContext()) as ctx:
                primary, backup = ReplyQueue(exc), ReplyQueue(reply())
                with self.assertRaises(type(exc)):
                    model(primary, backup).invoke("q")
                self.assertEqual((ctx.calls, ctx.retries, ctx.fallbacks), (1, 0, 0))
                self.assertFalse(backup.calls)

    def test_sync_prompt_pipeline_and_backup(self):
        primary, backup = ReplyQueue(TimeoutError(), HTTPFailure(429)), ReplyQueue(reply())
        chain = ChatPromptTemplate.from_template("Question: {q}") | model(primary, backup)
        with use_context(RunContext()) as ctx:
            self.assertEqual(chain.invoke({"q": "hi"}).content, "ok")
        self.assertEqual((ctx.calls, ctx.retries, ctx.fallbacks, ctx.failures), (3, 1, 1, 2))
        self.assertEqual(backup.calls[0]["extra_body"]["max_tokens"], 1024)
        self.assertEqual(ctx.tokens - ctx.estimated_tokens, 10)

    def test_sdk_retries_disabled_and_temperature_omitted(self):
        llm._build_client.cache_clear()
        try:
            with patch("langchain_openai.ChatOpenAI") as constructor, \
                    patch.dict(llm.PROVIDERS["openai"], api_key="fake"):
                llm._client(PRIMARY, None)
                constructor.assert_called_once_with(model="mock", api_key="fake", max_retries=0)
        finally:
            llm._build_client.cache_clear()

    def test_local_override_all_roles_and_disable_fallback(self):
        options = {"ASKDATA_LOCAL_MODEL": "gemma3:1b", "ASKDATA_LOCAL_PORT": "11435",
                   "ASKDATA_PLANNER_FALLBACK": "openai:remote"}
        with patch.dict(os.environ, options), patch.object(llm, "PROVIDER_FALLBACK", "other:remote"):
            for role in llm.MODEL_ROLES:
                wrapper = llm.get_llm(role)
                self.assertEqual(wrapper.primary, ("local", "gemma3:1b"))
                self.assertIsNone(wrapper.fallback)
            self.assertIn("127.0.0.1:11435", llm.describe_routing())
            with patch.dict(os.environ, ASKDATA_LOCAL_PORT="99999"), self.assertRaises(ValueError):
                llm.get_llm()
            with patch.dict(os.environ, ASKDATA_LOCAL_MODEL=" "), self.assertRaises(ValueError):
                llm.get_llm()

    def test_local_chat_completions_payload_with_mock_http(self):
        import httpx

        def fake_send(client, request, **kwargs):
            self.assertEqual(str(request.url), "http://127.0.0.1:11435/v1/chat/completions")
            self.assertEqual(request.headers["authorization"], "Bearer local-only")
            self.assertFalse(client.trust_env)
            self.assertFalse(client.follow_redirects)
            payload = json.loads(request.content)
            self.assertEqual(payload["max_tokens"], 50)
            self.assertNotIn("max_completion_tokens", payload)
            self.assertEqual(payload["model"], "gemma3:1b")
            return httpx.Response(200, request=request, json={
                "id": "local", "model": "gemma3:1b", "object": "chat.completion", "created": 1,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 1, "total_tokens": 12},
            })

        env = {"ASKDATA_LOCAL_MODEL": "gemma3:1b", "ASKDATA_LOCAL_PORT": "11435"}
        with patch.dict(os.environ, env), patch.object(httpx.Client, "send", fake_send), \
                use_context(RunContext()) as ctx:
            self.assertEqual(llm.get_llm().invoke("q", max_tokens=50).content, "ok")
        self.assertEqual(ctx.tokens, 12)

    def test_real_sdk_wraps_transport_timeout_without_hidden_retries(self):
        import httpx

        outbound = []
        def fake_send(client, request, **kwargs):
            outbound.append(request)
            if len(outbound) == 1:
                raise httpx.ReadTimeout("mock timeout", request=request)
            return httpx.Response(401, request=request, json={"error": {"message": "mock auth"}})

        env = {"ASKDATA_LOCAL_MODEL": "mock-sdk", "ASKDATA_LOCAL_PORT": "11435",
               "ASKDATA_PLANNER_RETRIES": "2"}
        with patch.dict(os.environ, env), patch.object(httpx.Client, "send", fake_send), \
                use_context(RunContext()) as ctx:
            from openai import AuthenticationError

            with self.assertRaises(AuthenticationError):
                llm.get_llm().invoke("q")
        self.assertEqual((len(outbound), ctx.calls, ctx.retries), (2, 2, 1))

    def test_single_half_open_probe_and_late_success_ignored(self):
        now = [0]
        circuit = llm.CircuitBreaker(threshold=1, cooldown_s=3, clock=lambda: now[0])
        with circuit.permit():  # late success from concurrent request
            with self.assertRaises(TimeoutError), circuit.permit():
                raise TimeoutError()
        with self.assertRaises(llm.CircuitOpen), circuit.permit():
            self.fail("must still be open")
        now[0] = 3
        with circuit.permit():
            with self.assertRaises(llm.CircuitOpen), circuit.permit():
                self.fail("only one probe")
        with circuit.permit():
            pass
        self.assertEqual(circuit.snapshot(), {"opens": 1, "rejected": 2, "probes": 1, "recoveries": 1})

    def test_ablation_regression(self):
        variants = run()["variants"]
        self.assertEqual(variants["retry_fallback"]["total"]["calls"], 58)
        self.assertEqual(variants["full"]["total"]["calls"], 38)
        self.assertEqual(variants["full"]["total"]["successes"], 17)
        self.assertEqual(variants["full"]["total"]["fallback_successes"], 9)
        self.assertEqual(variants["full"]["scenarios"]["unauthorized"]["retries"], 0)


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_pipeline_and_isolated_contexts(self):
        async def one(fail):
            client = ReplyQueue(*([TimeoutError(), reply()] if fail else [reply()]))
            chain = ChatPromptTemplate.from_template("{q}") | model(client)
            with use_context(RunContext()) as ctx:
                self.assertEqual((await chain.ainvoke({"q": "q"})).content, "ok")
                return ctx.calls
        self.assertEqual(await asyncio.gather(one(True), one(False)), [2, 1])
        self.assertIsNone(current_context())

    async def test_async_timeout_is_enforced(self):
        class Slow:
            async def ainvoke(self, *args, **kwargs):
                await asyncio.sleep(1)
        with use_context(RunContext()) as ctx:
            with self.assertRaises(asyncio.TimeoutError):
                await model(Slow(), retries=0, timeout=0.01).ainvoke("q")
        self.assertEqual(ctx.failures, 1)


if __name__ == "__main__":
    unittest.main()
