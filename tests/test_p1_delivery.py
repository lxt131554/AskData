"""No network. Use real SQLite, workflow, checks and response serialization."""
import json
import sqlite3
from contextlib import closing
from unittest.mock import Mock
import pytest

from backend.service import public_response
from backend.summary import summarizer
from backend.validation import full_repair as flow, repair_pipeline as repair
from backend.sql.sql_executor import execute_sql


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("ASKDATA_RESULT_CHECKS","1")
    monkeypatch.setenv("ASKDATA_TABLE_ANSWER","1")
    monkeypatch.setattr(flow, "_retrieve", lambda *a,**k:[{"table_name":"Track","field_name":"TrackId"}])
    monkeypatch.setattr(flow, "generate_cot", lambda *a,**k:{"output":"ids"})
    judge=Mock(return_value={"verdict":"pass","reason":"test"})
    monkeypatch.setattr(flow,"validate_result",judge)
    monkeypatch.setattr(summarizer,"get_llm",lambda *a:pytest.fail("Must render from rows"))

    def run(q,sql):
        monkeypatch.setattr(repair,"generate_sql",lambda *a:sql)
        outcome=flow.run_with_validation(q,verbose=False)
        return public_response(outcome,"test"), judge
    return run


@pytest.mark.parametrize("query,sql,reason",[
    ("Show the top 3", "SELECT TrackId FROM Track ORDER BY TrackId","incomplete_result"),
    ("Show the top 3", "SELECT TrackId FROM Track ORDER BY TrackId LIMIT 6","output_conflict"),
    ("Order by track ID", "SELECT TrackId FROM Track LIMIT 5","output_conflict"),
    ("Show two columns", "SELECT TrackId FROM Track LIMIT 1","output_conflict"),
])
def test_stop_before_judge(app,query,sql,reason):
    answer,judge=app(query,sql)
    assert not answer.success and answer.exit_reason==reason
    assert not answer.rows and not answer.analysis
    judge.assert_not_called()


def test_explicit_preview(app):
    answer,_=app("Preview track IDs","SELECT TrackId FROM Track")
    assert answer.success and answer.truncated and "预览" in answer.analysis
    assert "partial_preview" in answer.warnings


def test_rank_count_and_empty(app):
    for query,sql in [
        ("How many?", "SELECT COUNT(*) AS n FROM Track"),
        ("Show the top five by bytes", "SELECT TrackId, Bytes FROM Track ORDER BY Bytes DESC,TrackId LIMIT 5"),
        ("Top three", "SELECT TrackId FROM Track LIMIT 2"),
    ]:
        ans,_=app(query,sql)
        assert ans.success and json.loads(ans.analysis.splitlines()[1])==dict(columns=ans.columns,rows=ans.rows)
    empty,_=app("Track", "SELECT TrackId FROM Track WHERE TrackId<0")
    assert empty.success and "未返回" in empty.analysis


def test_warning_survives_to_both_judge_and_api(app):
    answer,judge=app("Show IDs","SELECT t.TrackId FROM Track t JOIN Album a ON t.TrackId=a.AlbumId LIMIT 2")
    assert answer.success and "join_key_review" in answer.warnings
    assert answer.warnings == judge.call_args.kwargs["cot"]["review_warnings"]


def test_truncated_not_summarized_as_full():
    data=execute_sql("SELECT TrackId FROM Track",max_rows=3)
    with pytest.raises(ValueError):
        summarizer.table_answer(data)


def test_date_bound_and_distinct_sets(tmp_path):
    db=tmp_path/"attendance.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""CREATE TABLE visit (person INTEGER, day TEXT, site TEXT);
            INSERT INTO visit VALUES (4,'2025-03-31 23:59:59','x'),(4,'2025-02-14','y'),
              (7,'2025-04-01 00:00:00','x'),(8,'2025-02-01','x'),(8,'2025-02-17','x');
        """)
    def values(sql):
        result=execute_sql(sql,db_path=db)
        assert result["success"]
        return [r[0] for r in result["rows"]]
    base="SELECT DISTINCT person FROM visit WHERE day>='2025-01-01' AND day"
    assert values(base+"<'2025-04-01' ORDER BY person")==[4,8]
    assert values(base+"<='2025-03-31' AND site='x' ORDER BY person")==[8]
    x="SELECT person FROM visit WHERE site='x'"
    y="SELECT person FROM visit WHERE site='y'"
    assert values(x+" INTERSECT "+y)==[4]
    assert values(x+" EXCEPT "+y+" ORDER BY person")==[7,8]
    assert values(x+" UNION "+y+" ORDER BY person")==[4,7,8]
    assert values(x+" INTERSECT "+y+" AND person>4")==[]
