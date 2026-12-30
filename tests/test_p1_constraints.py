"""Deterministic P1 checks against isolated data. No benchmark cases or model calls."""
from contextlib import closing
import sqlite3

import pytest

from backend.sql.sql_executor import execute_sql
from backend.validation.constraints import check_result


@pytest.fixture
def decide(tmp_path):
    db = tmp_path / "league.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""
            CREATE TABLE runner(runner_id INTEGER PRIMARY KEY, club TEXT, pts INTEGER);
            INSERT INTO runner VALUES (3, 'west', 17), (6, 'east', 19),
                                      (9, 'west', 17), (12, 'north', 4);
            CREATE TABLE badge(badge_id INTEGER PRIMARY KEY, runner_id INTEGER REFERENCES runner);
            INSERT INTO badge VALUES (3, 12), (9, 12);
            CREATE TABLE captains(club TEXT, person_id INTEGER);
            INSERT INTO captains VALUES ('west', 9), ('east', 6);
        """)

    def judge(query, sql, max_rows=100, **kwargs):
        result = execute_sql(sql, db_path=db, max_rows=max_rows)
        assert result["success"], result["error"]
        return check_result(query, sql, result, **kwargs)

    return judge


PLAYERS = "SELECT runner_id, pts FROM runner"
RANKED = PLAYERS + " ORDER BY pts DESC, runner_id"


@pytest.mark.parametrize("query", [
    "Give the top two runners", "Top-2 by score", "Show up to two rows.",
    "排名前两名的成员", "列出积分前2名", "最多返回2条",
])
def test_unambiguous_global_cap(decide, query):
    assert decide(query, RANKED)["reasons"] == ["row_limit"]
    assert decide(query, RANKED + " LIMIT 2")["action"] == "accept"
    assert decide(query, RANKED + " LIMIT 1")["action"] == "accept"
    assert decide(query, PLAYERS + " WHERE pts > 30")["action"] == "accept"


@pytest.mark.parametrize("query", [
    "top two including ties", "Top 2 with ties", "前两名，包含并列",
    "Top one per club", "各俱乐部前一名", "每组前两名", "最多返回2条每组",
    "First 2 records for each club", "Top 1 including all ties", "Top 1 percent of all scores",
    "First two days of practice", "Show the winners of 'Top Two'",
])
def test_no_invented_global_limit(decide, query):
    assert decide(query, RANKED, plan={"top_k": 1})["action"] == "accept"


def test_real_rank_and_tie_break(decide):
    with_rank = """WITH r AS (
      SELECT runner_id, RANK() OVER(ORDER BY pts DESC) AS pos FROM runner
    ) SELECT runner_id FROM r WHERE pos <= 2 ORDER BY runner_id"""
    assert decide("Top 2 with ties. Sort by runner ID.", with_rank)["action"] == "accept"
    assert decide("Top 2, break ties by ID", with_rank)["action"] == "reject"


def test_per_group_rank_can_exceed_single_cap(decide):
    ranked = """WITH r AS (
      SELECT club, runner_id, ROW_NUMBER() OVER(PARTITION BY club ORDER BY pts DESC) AS n FROM runner
    ) SELECT club, runner_id FROM r WHERE n <= 1"""
    assert decide("Top 1 per club", ranked)["action"] == "accept"
    assert decide("每个俱乐部前1名", ranked)["action"] == "accept"


def test_partial_preview_is_not_a_complete_answer(decide):
    assert decide("Show runner points", PLAYERS, 2)["reasons"] == ["truncated"]
    assert decide("不允许预览，提供所有成员", PLAYERS, 2)["action"] == "reject"
    assert decide("No preview please", PLAYERS, 2)["action"] == "reject"
    assert decide("预览成员", PLAYERS, 2) == dict(action="preview", reasons=[], warnings=["partial_preview"])
    assert decide("Preview the top one", RANKED, 2)["action"] == "reject"
    assert decide("Preview points", PLAYERS)["action"] == "accept"


@pytest.mark.parametrize("query", ["Sort by points", "show in ascending order", "按积分降序"])
def test_only_final_order_counts(decide, query):
    for sql in (PLAYERS + " /* ORDER BY pts */",
                "SELECT * FROM (" + RANKED + ")",
                "SELECT ROW_NUMBER() OVER (ORDER BY pts) FROM runner"):
        assert decide(query, sql)["reasons"] == ["missing_order"]
    assert decide(query, RANKED)["action"] == "accept"
    assert decide(query, PLAYERS + " WHERE pts = -1")["action"] == "accept"
    assert decide(query, PLAYERS + " LIMIT 1")["action"] == "accept"


def test_unordered_and_compound(decide):
    assert decide("Show runner IDs and points", PLAYERS)["action"] == "accept"
    assert decide("无需排序", PLAYERS)["action"] == "accept"
    assert decide("Do not sort by ID", PLAYERS)["action"] == "accept"
    union = PLAYERS + " UNION ALL " + PLAYERS + " ORDER BY pts"
    assert decide("Sort by points", union)["action"] == "accept"


def test_shape_and_order_with_aliases(decide):
    for query in ("Return exactly three columns", "显示三列", "Fields: runner_id, pts, club"):
        assert decide(query, PLAYERS)["reasons"] == ["column_count"]
    assert decide("输出列：pts、runner_id", PLAYERS)["reasons"] == ["column_order"]
    assert decide("Columns: runner_id, pts.", PLAYERS)["action"] == "accept"
    assert decide("Columns: player, total", PLAYERS)["action"] == "accept"


def test_join_and_non_fk_and_omitted_parent(decide):
    mixed = "SELECT r.pts FROM runner r JOIN badge b ON b.badge_id = r.runner_id"
    advice = decide("Show scores", mixed)
    assert advice["action"] == "accept" and "join_key_review" in advice["warnings"]
    assert not decide("Show scores", mixed.replace("badge_id", "runner_id"))["warnings"]
    legal = "SELECT c.club, r.pts FROM runner r JOIN captains c ON c.person_id = r.runner_id"
    assert decide("List captains and points", legal)["action"] == "accept"
    assert decide("List badge holder IDs", "SELECT DISTINCT runner_id FROM badge")["action"] == "accept"


def test_intersection_union_review(decide):
    sql = "SELECT COUNT(DISTINCT runner_id) FROM runner WHERE club IN ('east', 'west')"
    assert "set_operation_review" in decide("Members in both clubs", sql)["warnings"]
    assert not decide("Members in either club", sql)["warnings"]


def test_failure_is_never_a_preview():
    bad = {"success": False, "columns": ["pts"], "rows": [], "row_count": 0, "truncated": True}
    assert check_result("Preview", "SELECT 1", bad)["reasons"] == ["invalid_result"]
