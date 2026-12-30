"""Per-request model budget. No prompts, replies or credentials in snapshots."""

import math
import time
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from typing import Optional


class RunStopped(RuntimeError):
    """Terminal limit, never a transient model error."""


_context: ContextVar[Optional["RunContext"]] = ContextVar("askdata_run", default=None)


def current_context():
    return _context.get()


@contextmanager
def use_context(ctx):
    token = _context.set(ctx)
    try:
        yield ctx
    finally:
        _context.reset(token)


def _estimate(value):
    # Text prompts only. UTF-8 bytes plus framing is deliberately conservative
    # for this project's short chat messages. It is not a tokenizer or a bill.
    if hasattr(value, "to_string"):
        value = value.to_string()
    return len(str(value).encode("utf-8")) + 16


def _reported_tokens(reply):
    metadata = getattr(reply, "response_metadata", None) or {}
    for usage in (getattr(reply, "usage_metadata", None), metadata.get("token_usage")):
        if isinstance(usage, dict):
            total = usage.get("total_tokens")
            if isinstance(total, int) and total > 0:
                return total
    return None


class RunContext:
    """One context per question. Each actual SDK invocation consumes one call.

    Reserve prompt + capped output before sending, then reconcile with usage.
    Unknown usage (including errors) is estimated separately. A provider may
    return more than estimated. In that case reject the reply and stop the run.
    """

    def __init__(self, max_calls=12, max_tokens=32_000, timeout_s=90.0, *, clock=time.monotonic):
        if any(type(x) is not int or x < 0 for x in (max_calls, max_tokens)):
            raise ValueError("call and token limits must be non-negative integers")
        if not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("timeout_s must be finite and non-negative")
        self.max_calls, self.max_tokens = max_calls, max_tokens
        self._clock = clock
        self._started = clock()
        self._deadline = self._started + timeout_s
        self._lock = RLock()
        self._reserved = 0
        self.calls = self.tokens = self.estimated_tokens = 0
        self.retries = self.fallbacks = self.failures = 0
        self._roles = Counter()
        self.stop_reason = None

    def remaining(self):
        return max(0.0, self._deadline - self._clock())

    def _stop(self, reason):
        self.stop_reason = self.stop_reason or reason
        raise RunStopped(self.stop_reason)

    def check(self):
        # Using exactly the budget is valid. Only the next dispatch is blocked.
        with self._lock:
            if self.stop_reason or self.remaining() <= 0:
                self._stop("deadline")
            if self.tokens > self.max_tokens:
                self._stop("token_budget")

    def check_next(self, delay=0.0):
        with self._lock:
            self.check()
            if self.calls >= self.max_calls:
                self._stop("call_budget")
            if self.tokens + self._reserved >= self.max_tokens:
                self._stop("token_budget")
            if delay >= self.remaining():
                self._stop("deadline")

    def reserve(self, role, prompt, output_limit, *, retry=False, fallback=False):
        """Return (estimated input, permitted output) for one attempt."""
        prompt_cost = _estimate(prompt)
        with self._lock:
            self.check_next()
            available = self.max_tokens - self.tokens - self._reserved - prompt_cost
            if available < 1:
                self._stop("token_budget")
            output = min(output_limit, available)
            self._reserved += prompt_cost + output
            self.calls += 1
            self._roles[role] += 1
            self.retries += int(retry)
            self.fallbacks += int(fallback)
            return prompt_cost, output

    def settle(self, reservation, reply):
        """Always release a reservation, including on failed or cancelled calls."""
        prompt_cost, output = reservation
        total = _reported_tokens(reply)
        with self._lock:
            self._reserved -= prompt_cost + output
            if reply is None:
                self.failures += 1
            if total is None:
                total = prompt_cost
                if reply is not None:
                    total += _estimate(getattr(reply, "content", reply))
                self.estimated_tokens += total
            self.tokens += total

    def snapshot(self):
        with self._lock:
            return {
                "calls": self.calls,
                "calls_by_role": dict(self._roles),
                "retries": self.retries,
                "fallbacks": self.fallbacks,
                "failures": self.failures,
                "tokens": self.tokens,
                "estimated_tokens": self.estimated_tokens,
                "max_calls": self.max_calls,
                "max_tokens": self.max_tokens,
                "elapsed_s": round(self._clock() - self._started, 4),
                "remaining_s": round(self.remaining(), 4),
                "stop_reason": self.stop_reason,
            }
