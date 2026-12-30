"""Check the independently computed gold data against actual delivery rules."""
import json
from pathlib import Path
from checks.control import controls
from paired.fixed import fixed
from paired.offline import Script, Settings, ServiceRun, Catalog, probe

OUT=Path(__file__).resolve().parents[1]/"evidence/p2"


def test_sqlite_controls():
    data=controls()
    assert len(data)==121 and all(row["passed"] for row in data)
    assert data==json.loads((OUT/"controls.json").read_text(encoding="utf8"))


def test_regression_candidates():
    result=fixed()
    assert result==json.loads((OUT/"fixed.json").read_text(encoding="utf8"))


def test_low_values_ties_and_empty_pass_without_extra_calls():
    cat=Catalog("sales")
    for statement in ["SELECT 0 AS n", "SELECT 1 UNION ALL SELECT 1", "SELECT name FROM People WHERE 0"]:
        transport=Script([probe,statement,probe])
        answer=ServiceRun(cat,Settings("sales","H",True,True),transport)("最多返回 5 行")
        assert answer["success"] and len(transport.calls)==3


def test_business_config_is_independent_of_process_settings(monkeypatch):
    cat=Catalog("sales")
    monkeypatch.setenv("ASKDATA_SQL_ALLOWLIST","{}")
    monkeypatch.setenv("ASKDATA_SQL_MAX_ROWS","1")
    monkeypatch.setenv("ASKDATA_TABLE_ANSWER","0")
    monkeypatch.setenv("ASKDATA_LOCAL_MODEL","ignored")
    out=ServiceRun(cat,Settings("sales","H"),Script([probe,"SELECT id FROM People"]))("客户")
    assert out["success"] and out["metrics"]["calls"]==2 and out["result"]["row_count"]==4
