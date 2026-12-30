"""Role-based chat models behind a bounded, request-aware LangChain Runnable."""

import asyncio
import math
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from typing import Optional

import httpx
from langchain_core.runnables import Runnable
from tenacity import AsyncRetrying, Retrying, retry_if_exception, stop_after_attempt, wait_random_exponential

if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from backend.core.runtime import current_context
from config import MODEL_ROLES, PROVIDERS, PROVIDER_FALLBACK

DEFAULT_TEMPERATURE = 0
# Per-attempt timeout (seconds), retries after first attempt, output token limit.
_DEFAULTS = {
    "keyword": (5, 1, 256),
    "planner": (25, 1, 2048),
    "coder": (18, 1, 2048),
    "validator": (20, 1, 1536),
    "summarizer": (12, 1, 1024),
}


@dataclass(frozen=True)
class Policy:
    timeout_s: float
    retries: int
    output_limit: int
    backoff_s: float = 0.25

    def __post_init__(self):
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("model timeout must be finite and positive")
        if not 0 <= self.retries <= 3 or self.output_limit < 1:
            raise ValueError("model retries must be 0..3 and output limit must be positive")

    @classmethod
    def for_role(cls, role):
        timeout_s, retries, output_limit = _DEFAULTS[role]
        prefix = f"ASKDATA_{role.upper()}_"
        return cls(float(os.getenv(prefix + "TIMEOUT_S", timeout_s)),
                   int(os.getenv(prefix + "RETRIES", retries)), output_limit)


def _fallback_target(value):
    if not value:
        return None
    provider, _, model = value.partition(":")
    provider, model = provider.strip(), model.strip()
    if provider not in PROVIDERS or not model:
        raise ValueError("Model fallback must be a configured 'provider:model'")
    if not PROVIDERS[provider]["api_key"]:
        raise RuntimeError(f"Missing {PROVIDERS[provider]['key_env_var']} for fallback provider")
    return provider, model


def _routes(role):
    if role not in MODEL_ROLES:
        raise ValueError(f"Unknown model role {role!r}. Known roles: {', '.join(sorted(MODEL_ROLES))}")
    if "ASKDATA_LOCAL_MODEL" in os.environ:
        model = os.environ["ASKDATA_LOCAL_MODEL"].strip()
        if not model:
            raise ValueError("ASKDATA_LOCAL_MODEL cannot be blank")
        _local_port()
        return ("local", model), None
    # An explicit pin is fail-closed, including when other credentials exist.
    pin = os.getenv("ASKDATA_PROVIDER")
    if pin:
        if pin != "dashscope":
            raise ValueError("Unsupported provider pin")
        if not (PROVIDERS[pin].get("api_key") or "").strip():
            raise RuntimeError("Missing DASHSCOPE_API_KEY")
        return (pin, "deepseek-v4-pro"), None
    spec = MODEL_ROLES[role]
    if spec["provider"] == "dashscope":
        if not (PROVIDERS["dashscope"].get("api_key") or "").strip():
            raise RuntimeError("Missing DASHSCOPE_API_KEY")
        return ("dashscope", spec["model"]), None
    primary = spec["provider"], spec["model"]
    provider = PROVIDERS.get(primary[0])
    if provider is None:
        raise ValueError(f"Role {role!r} uses an unconfigured provider")
    explicit = _fallback_target(os.getenv(f"ASKDATA_{role.upper()}_FALLBACK"))
    if not provider["api_key"]:
        # Keep the old global variable scoped to missing credentials only.
        # Sending a live request to a secondary endpoint needs per-role opt-in.
        target = explicit or _fallback_target(PROVIDER_FALLBACK)
        if not target:
            raise RuntimeError(f"Role {role!r} requires {provider['key_env_var']} or an explicit fallback")
        return target, None
    return primary, explicit if explicit != primary else None


def resolve_role(role: str):
    return _routes(role)[0]


def _local_port():
    port = int(os.getenv("ASKDATA_LOCAL_PORT", "11435"))
    if not 1 <= port <= 65535:
        raise ValueError("ASKDATA_LOCAL_PORT must be in 1..65535")
    return port


def _client(target, temperature):
    port = _local_port() if target[0] == "local" else None
    return _build_client(target, temperature, port)


@lru_cache(maxsize=32)
def _build_client(target, temperature, port):
    from langchain_openai import ChatOpenAI

    name, model = target
    options = {"model": model, "max_retries": 0}
    if name == "local":
        # Strict loopback mode. Ignore environment proxies, do not follow
        # redirects or pass any provider credentials to the local service.
        options.update(
            api_key="local-only", base_url=f"http://127.0.0.1:{port}/v1",
            http_client=httpx.Client(trust_env=False, follow_redirects=False),
            http_async_client=httpx.AsyncClient(trust_env=False, follow_redirects=False),
            openai_proxy="", use_responses_api=False,
        )
    else:
        provider = PROVIDERS[name]
        options["api_key"] = provider["api_key"]
        if provider["base_url"] is not None:
            options["base_url"] = provider["base_url"]
        if name == "dashscope":
            if not (provider.get("api_key") or "").strip():
                raise RuntimeError("Missing DASHSCOPE_API_KEY")
            if model != "deepseek-v4-pro":
                raise ValueError("Only deepseek-v4-pro has calibrated limits")
            temperature = 0
            options.update(
                extra_body={"enable_thinking": False}, use_responses_api=False,
                http_client=httpx.Client(trust_env=False, follow_redirects=False),
                http_async_client=httpx.AsyncClient(trust_env=False, follow_redirects=False),
                openai_proxy="",
            )
    if temperature is not None:
        options["temperature"] = temperature
    return ChatOpenAI(**options)


def transient(error):
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    if status is not None:
        return status in {408, 429, 500, 502, 503, 504}
    if isinstance(error, (ConnectionError, TimeoutError, asyncio.TimeoutError,
                          httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)):
        return True
    # LangChain wraps the OpenAI SDK's APIConnectionError (including timeout)
    # again, so the immediate cause is not necessarily the httpx exception.
    if "openai" in sys.modules:
        from openai import APIConnectionError

        return isinstance(error, APIConnectionError)
    return False


class CircuitOpen(RuntimeError):
    pass


class CircuitBreaker:
    """One process-local circuit per provider/model, counting physical attempts.

    A generation prevents a late success on an older call closing a newer open
    circuit. After cooldown exactly one caller probes the primary.
    """

    def __init__(self, threshold=3, cooldown_s=30.0, *, clock=time.monotonic):
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self._lock = Lock()
        self._generation = 0
        self._failures = 0
        self._open_until = None
        self._probing = False
        self._opens = self._rejected = self._probes = self._recoveries = 0

    def snapshot(self):
        with self._lock:
            return {"opens": self._opens, "rejected": self._rejected,
                    "probes": self._probes, "recoveries": self._recoveries}

    @contextmanager
    def permit(self):
        with self._lock:
            if self._open_until is not None:
                if self._probing or self.clock() < self._open_until:
                    self._rejected += 1
                    raise CircuitOpen("model circuit open")
                self._probing = True
                self._probes += 1
            generation = self._generation
        try:
            yield
        except BaseException as error:
            self._record(generation, success=False, failed=transient(error))
            raise
        else:
            self._record(generation, success=True, failed=False)

    def _record(self, generation, *, success, failed):
        with self._lock:
            if generation != self._generation:
                return
            if self._probing and success:
                self._recoveries += 1
            self._probing = False
            if success:
                self._failures = 0
                self._open_until = None
            elif failed:
                self._failures += 1
                if self._failures >= self.threshold:
                    self._opens += 1
                    self._generation += 1
                    self._open_until = self.clock() + self.cooldown_s


_circuits = {}
_circuit_lock = Lock()


def _circuit(target):
    with _circuit_lock:
        if target not in _circuits:
            _circuits[target] = CircuitBreaker()
        return _circuits[target]


def _before_sleep(state):
    ctx = current_context()
    if ctx is not None:
        ctx.check_next(delay=state.next_action.sleep)


@dataclass
class _Attempt:
    client: object
    kwargs: dict
    reply: object = None


class ManagedModel(Runnable):
    """Only transient errors can retry or opt into a second model.

    The second model gets one attempt, and never bypasses upstream validation.
    Factories allow offline tests without installing or contacting any model.
    """

    def __init__(self, role, primary, fallback, policy, temperature=DEFAULT_TEMPERATURE,
                 *, client_factory=None, circuit_factory=None):
        self.role, self.primary, self.fallback = role, primary, fallback
        self.policy, self.temperature = policy, temperature
        self._client = client_factory or _client
        self._circuit = circuit_factory or _circuit

    def _targets(self):
        yield self.primary
        if self.fallback:
            yield self.fallback

    def _can_switch(self, target, error):
        return (target == self.primary and self.fallback is not None
                and (isinstance(error, CircuitOpen) or transient(error)))

    def _retry_options(self, target):
        return dict(
            retry=retry_if_exception(transient),
            stop=stop_after_attempt(1 + (self.policy.retries if target == self.primary else 0)),
            wait=wait_random_exponential(multiplier=self.policy.backoff_s, max=2.0),
            before_sleep=_before_sleep,
            reraise=True,
        )

    @contextmanager
    def _attempt(self, target, number, prompt, kwargs):
        ctx = current_context()
        if ctx is not None:
            ctx.check_next()
        request = _Attempt(self._client(target, self.temperature), dict(kwargs))
        args = request.kwargs
        timeout = min(float(args.pop("timeout", self.policy.timeout_s)), self.policy.timeout_s)
        limit = min(int(args.pop("max_tokens", self.policy.output_limit)),
                    int(args.pop("max_completion_tokens", self.policy.output_limit)),
                    self.policy.output_limit)
        if not math.isfinite(timeout) or timeout <= 0 or limit < 1:
            raise ValueError("timeout and output limit must be positive")
        try:
            with self._circuit(target).permit():
                if ctx is not None:
                    reservation = ctx.reserve(self.role, prompt, limit, retry=number > 1,
                                              fallback=target != self.primary)
                    limit = reservation[1]
                try:
                    args["timeout"] = min(timeout, ctx.remaining()) if ctx else timeout
                    if target[0] in {"deepseek", "local", "dashscope"}:
                        # New ChatOpenAI rewrites max_tokens to max_completion_tokens.
                        # Preserve the compatible Chat Completions field in the SDK body.
                        args["extra_body"] = {**args.get("extra_body", {}), "max_tokens": limit}
                        if target[0] == "dashscope":
                            args["extra_body"] = {"enable_thinking": False, "max_tokens": limit}
                            args["temperature"] = 0
                    else:
                        args["max_tokens"] = limit
                    yield request
                finally:
                    if ctx is not None:
                        ctx.settle(reservation, request.reply)
        finally:
            if ctx is not None:
                ctx.check()

    def invoke(self, input, config=None, **kwargs):
        for target in self._targets():
            try:
                for attempt in Retrying(**self._retry_options(target)):
                    with attempt, self._attempt(target, attempt.retry_state.attempt_number, input, kwargs) as req:
                        req.reply = req.client.invoke(input, config=config, **req.kwargs)
                        return req.reply
            except Exception as error:
                if not self._can_switch(target, error):
                    raise

    async def ainvoke(self, input, config=None, **kwargs):
        for target in self._targets():
            try:
                async for attempt in AsyncRetrying(**self._retry_options(target)):
                    with attempt, self._attempt(target, attempt.retry_state.attempt_number, input, kwargs) as req:
                        req.reply = await asyncio.wait_for(
                            req.client.ainvoke(input, config=config, **req.kwargs), req.kwargs["timeout"])
                        return req.reply
            except Exception as error:
                if not self._can_switch(target, error):
                    raise


def get_llm(role: str = "planner", temperature: Optional[float] = DEFAULT_TEMPERATURE):
    primary, fallback = _routes(role)
    return ManagedModel(role, primary, fallback, Policy.for_role(role), temperature)


def describe_routing() -> str:
    lines = ["Model routing:"]
    for role, spec in MODEL_ROLES.items():
        if "ASKDATA_LOCAL_MODEL" in os.environ or os.getenv("ASKDATA_PROVIDER"):
            _, model = resolve_role(role)
            if "ASKDATA_LOCAL_MODEL" in os.environ:
                lines.append(f"  {role:11} local     {model:22} 127.0.0.1:{_local_port()}")
            else:
                lines.append(f"  {role:11} dashscope {model:22} pinned")
            continue
        provider = PROVIDERS[spec["provider"]]
        status = "ok" if provider["api_key"] else f"MISSING {provider['key_env_var']}"
        lines.append(f"  {role:11} {spec['provider']:9} {spec['model']:22} {status}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe_routing())
