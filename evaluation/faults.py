"""Offline ablation for the production ManagedModel. Run python -m evaluation.faults.

Time and errors are scripted by logical request and within-request attempt.
Each scenario has fresh breakers. No key, remote call or database is needed.
"""

import json
from collections import Counter
from types import SimpleNamespace

from backend.core.llm import CircuitBreaker, CircuitOpen, ManagedModel, Policy
from backend.core.runtime import RunContext, use_context


class HTTPFailure(Exception):
    def __init__(self, status):
        self.status_code = status
        super().__init__(str(status))


PRIMARY, BACKUP = ("mock", "primary"), ("mock", "backup")

# Each tuple is (virtual second, primary first attempt, retry, backup).
# None = success. A backup response is observable only after a switch.
SCENARIOS = {
    "transient": [(t, code, None, None)
                  for t, code in enumerate(("timeout", 429, 500, 502, 503, 504))],
    "primary_outage": [
        *[(t, 503, 503, None) for t in range(8)],
        (31, 503, 503, None),  # one unsuccessful half-open probe
        (62, None, None, None), (63, None, None, None),
    ],
    "both_down": [(t, 503, 503, 503) for t in range(4)],
    "unauthorized": [(t, 401, None, None) for t in range(3)],
    "invalid_request": [(t, 400, None, None) for t in range(2)],
}

# One-factor comparisons for both adding circuit breaking and adding fallback.
VARIANTS = {
    "single_attempt": (0, False, False),
    "retry_only": (1, False, False),
    "retry_circuit": (1, True, False),
    "retry_fallback": (1, False, True),
    "full": (1, True, True),
}


class ScriptedChat:
    def __init__(self):
        self.events = []

    def invoke(self, prompt, **kwargs):
        event = self.events.pop(0)
        if event == "timeout":
            raise TimeoutError("injected timeout")
        if event is not None:
            raise HTTPFailure(event)
        return SimpleNamespace(content="ok", usage_metadata={"total_tokens": 16})


def evaluate(scenario, retries, circuit, fallback):
    now = 0
    clients = {target: ScriptedChat() for target in (PRIMARY, BACKUP)}
    breakers = {target: CircuitBreaker(threshold=3 if circuit else 10_000, clock=lambda: now)
                for target in clients}
    model = ManagedModel(
        "planner", PRIMARY, BACKUP if fallback else None,
        Policy(timeout_s=25, retries=retries, output_limit=2048, backoff_s=0),
        client_factory=lambda target, temp: clients[target],
        circuit_factory=breakers.__getitem__,
    )
    counts = Counter(requests=len(scenario), successes=0, calls=0, retries=0,
                     fallback_calls=0, fallback_successes=0)
    for now, first, retry, backup in scenario:
        clients[PRIMARY].events = [first, retry]
        clients[BACKUP].events = [backup]
        with use_context(RunContext(clock=lambda: now)) as ctx:
            try:
                model.invoke("offline fixture")
            except (HTTPFailure, TimeoutError, CircuitOpen):
                pass
            else:
                counts["successes"] += 1
                counts["fallback_successes"] += int(ctx.fallbacks > 0)
            counts["calls"] += ctx.calls
            counts["retries"] += ctx.retries
            counts["fallback_calls"] += ctx.fallbacks
    counts["primary_calls"] = counts["calls"] - counts["fallback_calls"]
    for key, value in breakers[PRIMARY].snapshot().items():
        counts[f"primary_{key}"] = value
    return dict(counts)


def run():
    variants = {}
    for name, options in VARIANTS.items():
        scenarios = {label: evaluate(script, *options) for label, script in SCENARIOS.items()}
        totals = Counter()
        for metrics in scenarios.values():
            totals.update(metrics)
        variants[name] = {"total": dict(totals), "scenarios": scenarios}
    return {
        "scope": "Deterministic fake chat transport only. No SQL or live models. Not online reliability.",
        "protocol": "One request per scripted event; reset breakers between scenarios; zero backoff for replay.",
        "metrics": {
            "successes": "logical requests returning a model response (400/401 intentionally fail)",
            "calls": "physical model attempts, including retries and backup calls; excludes circuit refusals",
            "retries": "additional primary attempts actually issued",
            "fallback_successes": "success via backup; divide by fallback_calls, not total requests",
            "primary_rejected": "circuit refusals, including blocked retries",
        },
        "variants": variants,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=True))
