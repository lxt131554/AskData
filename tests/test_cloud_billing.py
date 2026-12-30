"""Offline billing replay with the two closed pilots and a synthetic interrupted run."""
from datetime import timedelta
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import pytest

from experiments import cloud_billing as billing


@pytest.fixture
def pilot():
    # Only the 9 closed development requests, even when test inference is still active.
    runtime = billing.ROOT / ".runtime"
    runtime.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=runtime) as temp:
        src = Path(temp) / "source"
        for batch in ("voucher_01", "roles_01"):
            (src / batch).mkdir(parents=True)
            for filename in ("run.json", "raw.jsonl", "dispatch.jsonl"):
                copyfile(billing.SOURCE / batch / filename, src / batch / filename)
        with (billing.SOURCE / "ledger.jsonl").open("rb") as ledger:
            (src / "ledger.jsonl").write_bytes(b"".join(islice(ledger, 18)))
        yield src


def replace(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


@pytest.fixture
def resumed(pilot, monkeypatch):
    """Recreate the exact gap and rotation without reading any live test batch."""
    core = pilot / "core_01"
    core.mkdir()
    ledger = pilot / "ledger.jsonl"
    events = billing.read_rows(ledger)
    start = billing.utc(events[-1]["utc"]) + timedelta(days=1)
    first = billing.read_rows(pilot / "roles_01/run.json")[0]
    ids = [q["id"] for q in billing.read_rows(billing.ROOT / "phase2/test.jsonl")]
    spec = dict(first, split="test", stage="core", groups="AEFH", ids=ids, pilot="roles_01",
                started_utc=start.isoformat(), max_calls=648)
    replace(core / "run.json", [spec])
    dispatched, records = [], []

    def stamp():
        return (start + timedelta(seconds=len(events))).isoformat()

    def send(key, role):
        n = len(dispatched) + 10
        reserve = dict(event="reserve", n=n, batch=core.name, key=key, role=role, pilot=False,
                       utc=stamp(), input_bound=1124, output_bound=20, tokens=1144, micro_cny=13968)
        dispatched.append(dict(number=n - 9, global_number=n, utc=reserve["utc"], key=key))
        events.append(reserve)
        if n not in (396, 399):
            events.append(dict(reserve, event="settle", input=100, output=10, utc=stamp(),
                               tokens=110, micro_cny=1440))
        if n == 399:
            return dict(role=role, global_number=n, limit=20, timeout_s=5, ms=25, prompt_bytes=100,
                        prompt_sha="b"*64, error="OpenAIConnectionError", input_tokens=None,
                        output_tokens=None, micro_cny=None, reserved_micro_cny=13968)
        if not 385 <= n <= 396:
            return dict(role=role, global_number=n, limit=20, timeout_s=5, ms=25, prompt_bytes=100,
                        prompt_sha="a"*64, model=billing.MODEL, request_id=f"sample-{n}",
                        content="sample", http_status=200, finish="stop", input_tokens=100,
                        output_tokens=10, cached_tokens=80, micro_cny=1440)

    def save_rows():
        replace(ledger, events)
        replace(core / "raw.jsonl", records)
        replace(core / "dispatch.jsonl", dispatched)

    for pos, key in enumerate(billing.verify_manifest(spec, first)):
        uid, group = key
        if pos == 185:
            assert key == ["T047", "H"] and len(dispatched) == 375
            for role in ["planner", "coder", "validator"] * 4:
                send(key, role)
            save_rows()
            marker = dict(lost_key=key, completed_before=pos, orphan_dispatches=dispatched[-12:])
            for path in (ledger, core / "raw.jsonl", core / "dispatch.jsonl"):
                data = path.read_bytes()
                pin = len(data), sha256(data).hexdigest()
                monkeypatch.setitem(billing.INTERRUPTED_PREFIXES, path.stem, pin)
                marker[path.stem + "_bytes"], marker[path.stem + "_sha256"] = pin
            replace(core / "interruption.json", [marker])
        roles = ["coder"]
        if group == "F":
            roles = ["planner", "coder"]
        if group == "H":
            roles = ["planner", "coder", "validator", "summarizer"]
            if pos < 20:
                roles.insert(2, "coder")
        began = stamp()
        if pos == 185:
            roles[-1] = "validator"  # RunContext reserves this retry, Wallet blocks it.
        calls = [send(key, role) for role in (roles[:-1] if pos == 185 else roles)]
        record = dict(id=uid, group=group, version=spec["version"], success=True, exit="done",
                      start=began, end=stamp(), ms=1000, attempts=[], calls=calls)
        if group == "H":
            record["metrics"] = dict(calls=len(roles), tokens=110*len(calls), retries=0,
                                     calls_by_role={role: roles.count(role) for role in roles})
        if pos == 185:
            record.update(success=False, exit="missing_usage")
            record["metrics"].update(retries=1, tokens=452, estimated_tokens=232)
        records.append(record)
    save_rows()
    return pilot


def test_interrupted_meter(resumed):
    report, questions, calls=billing.audit(resumed)
    assert report["interruptions"]["core_01/H"]["calls"]==12
    assert report["totals"]["unknown_usage"]==2
    assert report["totals"]["unknown_estimates"]==13
    assert report["response_issues"]==[399] and report["totals"]["estimated_micro_cny"] is None
    assert len(questions)==245 and len(calls)==12+sum(q["calls"] for q in questions)
    assert [x["global_number"] for x in calls]==list(range(1,len(calls)+1))


def test_modified_interruption_must_fail(resumed):
    marker=resumed/"core_01/interruption.json"
    rec=json.loads(marker.read_text(encoding="utf8"))
    rec["orphan_dispatches"].pop()
    replace(marker,[rec])
    with pytest.raises(ValueError,match="interruption dispatches"):
        billing.audit(resumed)


def test_closed_pilot_cost_and_output(pilot):
    out = pilot.parent / "review"
    files = {p: p.read_bytes() for p in pilot.rglob("*.json*")}
    report = billing.write(pilot, out)
    assert files == {p: p.read_bytes() for p in pilot.rglob("*.json*")}
    assert json.loads((out / "summary.json").read_text(encoding="utf8")) == report
    assert "0.095920" in (out / "README.md").read_text(encoding="utf8")
    assert report["totals"]["calls"] == 9
    assert report["totals"]["estimated_micro_cny"] == 95920
    assert report["totals"]["billed_micro_cny"] is None
    assert report["budget"]["used"] == dict(calls=9, tokens=10639, micro_cny=132528, pilot_micro_cny=47640)
    assert report["budget"]["peak"]["pilot_micro_cny"] == 106944
    assert report["arms"]["voucher_01/A"]["estimated_micro_cny"] == 27928
    assert report["arms"]["roles_01/H"]["retries"] == 0
    assert report["batches"]["voucher_01"]["checked_projection"] == billing.PROJECTIONS["dev"]
    assert report["batches"]["voucher_01"]["manifest_projection"] != billing.PROJECTIONS["dev"]
    questions = billing.read_rows(out / "questions.jsonl")
    assert len(questions) == 5 and questions[-1]["global_numbers"] == [6, 7, 8, 9]
    calls = billing.read_rows(out / "calls.jsonl")
    assert [c["global_number"] for c in calls] == list(range(1, 10))
    assert calls[1]["estimated_micro_cny"] == (1923 - 1792) * 12 + 1792 + 26 * 24
    assert all("content" not in c for c in calls)


def test_unreported_cache_stays_unknown(pilot):
    raw = pilot / "roles_01/raw.jsonl"
    records = billing.read_rows(raw)
    records[-1]["calls"][-1]["cached_tokens"] = None
    replace(raw, records)
    report, questions, calls = billing.audit(pilot)
    for item in (calls[-1], questions[-1], report["totals"]):
        assert item["estimated_micro_cny"] is None
    assert report["totals"]["unknown_estimates"] == 1
    assert report["totals"]["budget_micro_cny"] == 132528
    assert report["totals"]["known_subtotal_micro_cny"] == 95920 - 3552


def test_failed_call_retains_reservation(pilot):
    ledger = pilot / "ledger.jsonl"
    events = billing.read_rows(ledger)
    replace(ledger, events[:-1])
    raw = pilot / "roles_01/raw.jsonl"
    records = billing.read_rows(raw)
    record = records[-1]
    record.update(success=False, exit="APITimeoutError")
    call = record["calls"][-1]
    call.update(error="APITimeoutError", input_tokens=None, output_tokens=None,
                cached_tokens=None, micro_cny=None, reserved_micro_cny=events[-2]["micro_cny"])
    for key in ("content", "model", "http_status", "request_id", "finish"):
        call.pop(key)
    replace(raw, records)
    report, questions, calls = billing.audit(pilot)
    assert calls[-1]["error"] == questions[-1]["exit"] == "APITimeoutError"
    assert report["totals"]["unknown_usage"] == 1
    assert report["totals"]["estimated_micro_cny"] is None
    assert report["totals"]["pending_micro_cny"] == 29592
    assert report["budget"]["used"]["micro_cny"] == 132528 - 3552 + 29592
    assert report["response_issues"] == [9]


@pytest.mark.parametrize("filename,key,value,error", [
    ("ledger.jsonl", "n", 2, "ledger sequence"),
    ("ledger.jsonl", "micro_cny", 0, "ledger amount"),
    ("voucher_01/dispatch.jsonl", "number", 2, "dispatch"),
    ("voucher_01/raw.jsonl", "version", "another version", "version"),
    ("voucher_01/run.json", "fallback", "other", "protocol"),
    ("voucher_01/run.json", "projection", "unrecognized", "projection"),
])
def test_reject_damaged_evidence(pilot, filename, key, value, error):
    path = pilot / filename
    records = billing.read_rows(path)
    records[0][key] = value
    replace(path, records)
    with pytest.raises(ValueError, match=error):
        billing.audit(pilot)


@pytest.mark.parametrize("limit,cap", [("micro_cny", 160000), ("pilot_micro_cny", 90000),
                                         ("tokens", 11000), ("calls", 8)])
def test_reserve_checks_all_limits_before_settlement(pilot, monkeypatch, limit, cap):
    monkeypatch.setitem(billing.LIMITS, limit, cap)
    with pytest.raises(ValueError, match=f"budget {limit}"):
        billing.replay(billing.read_rows(pilot / "ledger.jsonl"))


def test_active_lock_and_output_protection(pilot):
    with pytest.raises(ValueError, match="inside original"):
        billing.write(pilot, pilot / "voucher_01")
    (pilot / "active.lock").touch()
    with pytest.raises(ValueError, match="active run"):
        billing.write(pilot, pilot.parent / "review")
    assert not (pilot.parent / "review").exists()


@pytest.mark.parametrize("stage,groups,first_two", [
    ("core", "AEFH", "AEFHEFHA"),
    ("bfs", "D", "DD"),
])
def test_frozen_test_ids_and_rotation(pilot, stage, groups, first_two):
    first = billing.read_rows(pilot / "roles_01/run.json")[0]
    ids = [q["id"] for q in billing.read_rows(billing.ROOT / "phase2/test.jsonl")]
    spec = dict(first, split="test", stage=stage, groups=groups, ids=ids, pilot="roles_01")
    expected = billing.verify_manifest(spec, first)
    assert len(expected) == len(groups) * 60
    assert "".join(group for _, group in expected[:len(first_two)]) == first_two
    with pytest.raises(ValueError, match="question order"):
        billing.verify_manifest(dict(spec, ids=ids[:-1]), first)


@pytest.mark.parametrize("key,value,error", [
    ("request_id", "duplicate", "duplicate request id"),
    ("global_number", 8, "call sequence"),
    ("cached_tokens", 99999, "cache"),
    ("input_tokens", 1, "usage"),
    ("ms", -1, "request limits"),
])
def test_corrupt_last_call(pilot, key, value, error):
    raw = pilot / "roles_01/raw.jsonl"
    records = billing.read_rows(raw)
    if key == "request_id":
        value = records[-1]["calls"][-2][key]
    records[-1]["calls"][-1][key] = value
    replace(raw, records)
    with pytest.raises(ValueError, match=error):
        billing.audit(pilot)


def test_phantom_retry_is_not_a_repair_round(pilot):
    raw = pilot / "roles_01/raw.jsonl"
    records = billing.read_rows(raw)
    records[-1]["metrics"]["retries"] = 1
    replace(raw, records)
    with pytest.raises(ValueError, match="H retries"):
        billing.audit(pilot)
