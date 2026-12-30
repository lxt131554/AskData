"""Offline, repeatable checks of the delivered P0 run and new diagnostics."""
from collections import Counter
import re
import sqlite3
from contextlib import closing

import pytest

from evaluation.common import cases, matches
from evaluation.data.build import DB
from phase2 import compare, probes, reference
from phase2.prepare import P, digest

DIR=P/"runs/local8"


def test_reproduces_original_answers_without_reference_sql():
    with closing(sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)) as db:
        calculated=reference.recompute(db)
    assert len(calculated)==60
    for c in cases():
        assert matches(c,dict(success=True,rows=calculated[c["id"]]))


def test_extra_fixtures_have_valid_python_controls_and_reproduce():
    original=digest(DB)
    details=probes.replay(probes.read(DIR/"semantic.jsonl"))
    assert digest(DB)==original
    assert details==compare.read(DIR/"probes.json")
    assert len(details)==8 and all(x["details"] for x in details)


def test_stale_evidence_and_ledger_are_rejected(tmp_path):
    raw=probes.read(DIR/"raw.jsonl")
    spec=compare.read(DIR/"run.json")
    assert compare.align(DIR,spec,raw)==compare.read(DIR/"comparison.json")["integrity"]
    spec["version"]="different"
    with pytest.raises(ValueError,match="mixed inference versions"):
        compare.align(DIR,spec,raw)
    (tmp_path/"dispatch.jsonl").write_text('{"number":2}\n',encoding="utf8")
    with pytest.raises(ValueError,match="ledger gap"):
        compare.align(tmp_path,spec,raw)


def test_prefixes_keep_failures_and_rejects():
    def call():
        return {"input_tokens":5,"output_tokens":2}
    def row(uid,n,positions):
        return dict(id=uid,group="H",calls=[call() for _ in range(n)],
                    attempts=[dict(call=j) for j in positions])
    raw=[row("no_sql",1,[]),row("repair",4,[2,3]),row("reject",3,[2])]
    scored={("no_sql","H"):dict(outcomes=[],final=False),
            ("repair","H"):dict(outcomes=[dict(executed=False,matched=False),dict(executed=True,matched=True)],final=True),
            ("reject","H"):dict(outcomes=[dict(executed=True,matched=True)],final=False)}
    report=compare.prefixes(raw,scored)
    assert [s["calls"] for s in report.values()]==[5,6,8]
    assert [s["tokens_known"] for s in report.values()]==[35,42,56]
    assert [s["matched"] for s in report.values()]==[["reject"],["repair","reject"],["repair"]]


def test_all_arms_account_for_failures_and_matches():
    raw=probes.read(DIR/"raw.jsonl")
    scores=probes.read(DIR/"scores.jsonl")
    base=probes.read(DIR/"semantic.jsonl")
    assert [compare.key(r) for r in raw]==[compare.key(r) for r in scores]==[compare.key(r) for r in base]
    assert len(raw)==540
    checks=compare.joined_status(base,compare.read(DIR/"probes.json"))
    first=compare.read(DIR/"first_checks.json")
    initial=compare.joined_status(first["base"],first["extra"])
    comparison=compare.read(DIR/"comparison.json")
    assert comparison["integrity"]["calls"]==sum(len(r["calls"]) for r in raw)
    for g,group in comparison["groups"].items():
        s=[r for r in scores if r["group"]==g]
        assert len(s)==60
        assert sum(row["final"] for row in s)==group["all"]["final"]
        assert group["all"]["net"]==group["all"]["final"]-group["all"]["first"]
        assert set(group["survived"])=={i for (i,k),v in checks.items() if k==g and v=="survived"}
        assert set(group["first_survived"])=={i for (i,k),v in initial.items() if k==g and v=="survived"}
        assert group["all"]["replay_errors"]==group["all"]["truncation_changes"]==0
        assert group["prefixes"]["delivered"]["calls"]==group["all"]["calls"]
    assert comparison["groups"]["H"]["by_check"]["improved"]==["T039"]
    assert comparison["groups"]["H"]["by_first"]["regressed"]==["T041"]
    assert comparison["paired"]["DE"]["coverage"]["difference_pp"]==16.667


def test_h_case_notes_are_consistent():
    comparison=compare.read(DIR/"comparison.json")["groups"]["H"]
    raw=probes.read(DIR/"raw.jsonl")
    lines=(P/"H逐题诊断.md").read_text(encoding="utf8").splitlines()
    notes=[list(map(str.strip,s.split("|")[1:-1])) for s in lines if re.match(r"^\| T\d{3} \|",s)]
    assert len(notes)==60
    assert len({x[0] for x in notes})==60
    for uid,ln,number,state,matched,status,tag,note in notes:
        r=raw[int(ln)-1]
        assert compare.key(r)==(uid,"H")
        assert str(len(r["attempts"]))==number
        assert (matched=="匹配")== (uid in comparison["prefixes"]["delivered"]["matched"])
        assert (status=="证伪")== (uid in comparison["disproved"])
        assert (status=="未证伪")== (uid in comparison["survived"])
    assert Counter(x[-2] for x in notes)=={"—":10,"1":2,"4":13,"5":11,"6":1,"7":11,"8":12}

