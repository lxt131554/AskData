"""Process-local admission, bounded metadata history and public response contracts."""
import hashlib
import logging
import secrets
import time
from collections import Counter, OrderedDict, deque
from threading import Lock

from pydantic import BaseModel, ConfigDict, Field


logger = logging.getLogger("askdata.api")

# Never copy exception text, model messages or internal traces into failures.
MESSAGES = {
    "clarify": "请明确统计口径，例如地区按常住地还是账单地，库存按现存量还是扣除预留后的可用量。",
    "uncertain": "当前证据不足以验证结果，请明确查询条件。",
    "incomplete_result": "Result truncated. Narrow the query or explicitly request a preview.",
    "output_conflict": "The result conflicts with an explicit output constraint. Please clarify the request.",
    "sql_policy": "The generated query did not meet the read-only policy.",
    "sql_timeout": "The database time limit was reached. Narrow the request.",
    "sql_resource": "The database result exceeded the resource limit. Narrow the request.",
    "sql_execution": "The database could not execute the generated query.",
    "repeated_sql": "The same query failed again. Try rephrasing the question.",
    "invalid_result": "The query result could not be verified.",
    "invalid_plan": "A valid query plan could not be created.",
    "invalid_verdict": "The answer could not be verified.",
    "no_candidates": "No relevant fields were found. Try naming a data category.",
    "schema_budget": "The requested data spans too many fields. Narrow the request.",
    "deadline": "The request timed out.",
    "token_budget": "The model token limit was reached.",
    "call_budget": "The model call limit was reached.",
    "rounds_exhausted": "The answer could not be verified within the repair limit.",
    "model_error": "The model service is currently unavailable.",
    "retrieval_error": "The schema search is currently unavailable.",
    "internal_error": "The request failed unexpectedly.",
    "busy": "All query slots are busy. Try again shortly.",
    "invalid_request": "Send one non-empty question of at most 2,000 characters.",
    "session_missing": "This session is unavailable or expired.",
}
STAGES = {"retrieval", "planner", "sql", "validator", "summarizer"}
REPAIR_STAGES = STAGES | {
    "schema_retrieval", "cot_generation", "sql_generation", "sql_execution",
    "Schema retrieval", "CoT planning", "SQL generation", "SQL execution",
}


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    question: str = Field(min_length=1, max_length=2000)


class Timing(BaseModel):
    stage: str
    ms: float = Field(ge=0, allow_inf_nan=False)


class Usage(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    calls: int = Field(default=0, ge=0)
    tokens: int = Field(default=0, ge=0)
    estimated_tokens: int = Field(default=0, ge=0)
    retries: int = Field(default=0, ge=0)
    fallbacks: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)
    sql_generations: int = Field(default=0, ge=0)
    elapsed_s: float = Field(default=0, ge=0)


class QueryResponse(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    success: bool
    trace_id: str
    exit_reason: str
    message: str | None = None
    analysis: str | None = None
    sql: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[str | int | float | None]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    warnings: list[str] = Field(default_factory=list)
    repair_rounds: int = Field(default=0, ge=0)
    repair_history: list[dict] = Field(default_factory=list)
    trace: list[Timing] = Field(default_factory=list)
    metrics: Usage = Field(default_factory=Usage)


def failure(trace_id, reason):
    return QueryResponse(success=False, trace_id=trace_id, exit_reason=reason, message=MESSAGES[reason])


def public_response(out, trace_id):
    ok = out["success"] is True
    result = out.get("result") or {}
    reason = "success" if ok else out.get("exit_reason", "rounds_exhausted")
    if ok and (result.get("success") is False or result.get("error_code") or result.get("error")):
        ok, reason = False, "invalid_result"
    if not ok and reason not in MESSAGES:
        reason = "internal_error"
    history = []
    for repair in out.get("repair_history", []):
        row = {"round": int(repair["round"]), "problem": "Verification failed."}
        for key in ("error_stage", "callback_module"):
            value = repair.get(key)
            row[key] = value if value in REPAIR_STAGES else "unknown"
        history.append(row)
    details = {}
    if ok:
        details = dict(analysis=out["analysis"], sql=result["sql"], columns=result["columns"],
                       rows=[list(row) for row in result["rows"]], row_count=len(result["rows"]),
                       truncated=result.get("truncated", False),
                       warnings=(out.get("checks") or {}).get("warnings", []))
    return QueryResponse(
        success=ok, trace_id=trace_id, exit_reason=reason, message=MESSAGES.get(reason),
        repair_rounds=out.get("rounds_used", 0), repair_history=history,
        metrics=Usage.model_validate(out.get("metrics", {})),
        trace=[Timing(stage=step["stage"], ms=step["ms"])
               for step in out.get("trace", []) if step.get("stage") in STAGES],
        **details,
    )


class QueryService:
    """All mutations are under one short lock. No model I/O runs inside it."""

    def __init__(self, limit=4, *, ttl=1800, max_sessions=128, history_size=5, clock=time.monotonic):
        if min(limit, ttl, max_sessions, history_size) <= 0:
            raise ValueError("service limits must be positive")
        self.limit, self.ttl = limit, ttl
        self.max_sessions, self.history_size = max_sessions, history_size
        self._clock, self._lock = clock, Lock()
        self._active = self._peak = self._rejected = 0
        self._total_ms = 0.0
        self._outcomes = Counter()
        self._sessions = OrderedDict()

    def try_enter(self):
        """Return the admission timestamp, or None when all slots are busy."""
        with self._lock:
            if self._active >= self.limit:
                self._rejected += 1
                return None
            self._active += 1
            self._peak = max(self._peak, self._active)
            return self._clock()

    @staticmethod
    def _key(token):
        if not token or len(token) != 43:
            return None
        return hashlib.sha256(token.encode()).digest()

    def _expire(self, now):
        # Ordered by last completed query. Reading history never extends TTL.
        while self._sessions and next(iter(self._sessions.values()))[0] <= now:
            self._sessions.popitem(last=False)

    def finish(self, token, answer, start):
        with self._lock:
            self._active -= 1
            now = self._clock()
            elapsed_ms = round((now - start) * 1000, 3)
            self._outcomes[answer.exit_reason] += 1
            self._total_ms += elapsed_ms
            self._expire(now)
            key = self._key(token)
            if key in self._sessions:
                _, entries = self._sessions.pop(key)
            else:
                # Never accept a caller-selected session ID.
                token = secrets.token_urlsafe(32)
                key = self._key(token)
                entries = deque(maxlen=self.history_size)
                if len(self._sessions) >= self.max_sessions:
                    self._sessions.popitem(last=False)
            entries.append({"trace_id": answer.trace_id, "exit_reason": answer.exit_reason,
                            "elapsed_ms": elapsed_ms, "repair_rounds": answer.repair_rounds})
            self._sessions[key] = (now + self.ttl, entries)
        logger.info("trace_id=%s outcome=%s elapsed_ms=%s", answer.trace_id, answer.exit_reason, elapsed_ms)
        return token

    def history(self, token, *, clear=False):
        with self._lock:
            self._expire(self._clock())
            key = self._key(token)
            if key not in self._sessions:
                return None
            if clear:
                del self._sessions[key]
                return []
            return list(self._sessions[key][1])

    def metrics(self):
        with self._lock:
            self._expire(self._clock())
            done = sum(self._outcomes.values())
            return {"limit": self.limit, "active": self._active, "peak": self._peak,
                    "completed": done, "rejected": self._rejected, "outcomes": dict(self._outcomes),
                    "mean_ms": round(self._total_ms / done, 3) if done else None,
                    "sessions": len(self._sessions)}
