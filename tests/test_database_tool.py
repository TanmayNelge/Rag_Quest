from tools.database import extract_sql, query_database

APPROVER_SQL = """```sql
SELECT p.payout_id AS payouts__payout_id,
       e.emp_id    AS employees__emp_id,
       e.name      AS approver_name
FROM payouts p JOIN employees e ON e.emp_id = p.approved_by
WHERE p.payout_id = 'PAY-0001'
```"""


def test_extract_sql_strips_fences():
    assert extract_sql("```sql\nSELECT 1\n```") == "SELECT 1"
    assert extract_sql("SELECT 2") == "SELECT 2"


def test_result_follows_the_team_shape(enterprise_db, fake_llm):
    out = query_database("Who approved payout PAY-0001?", llm=fake_llm(APPROVER_SQL), db_path=enterprise_db)
    assert out["error"] is None
    assert isinstance(out["results"], list) and all(isinstance(r, str) for r in out["results"])
    assert isinstance(out["citations"], list) and all(isinstance(c, str) for c in out["citations"])


def test_who_approved_payout_has_row_level_citations(enterprise_db, fake_llm):
    llm = fake_llm(APPROVER_SQL)
    out = query_database("Who approved payout PAY-0001?", llm=llm, db_path=enterprise_db)

    assert out["rows"][0]["approver_name"] == "Meera Iyer"
    assert "approver_name=Meera Iyer" in out["results"][0]
    assert "payouts.payout_id=PAY-0001" in out["results"][0]
    assert out["citations"] == ["[SQL: payouts:PAY-0001]", "[SQL: employees:EMP-031]"]
    assert out["row_citations"] == [["[SQL: payouts:PAY-0001]", "[SQL: employees:EMP-031]"]]
    assert "PAY-0001" in llm.prompts[0] and "row key for citations" in llm.prompts[0]


def test_retries_with_error_feedback(enterprise_db, fake_llm):
    llm = fake_llm(
        "SELECT payout_id AS payouts__payout_id, approver FROM payouts",    # bad column
        "SELECT payout_id AS payouts__payout_id, approved_by FROM payouts WHERE payout_id='PAY-0001'",
    )
    out = query_database("Who approved PAY-0001?", llm=llm, db_path=enterprise_db)

    assert out["error"] is None
    assert len(out["attempts"]) == 2 and out["attempts"][0]["error"]
    assert "no such column" in llm.prompts[1]            # the error was fed back
    assert out["citations"] == ["[SQL: payouts:PAY-0001]"]


def test_dangerous_sql_is_rejected_then_gives_up(enterprise_db, fake_llm):
    llm = fake_llm("DROP TABLE payouts", "DELETE FROM payouts", "UPDATE payouts SET net_inr=0")
    out = query_database("wipe it", llm=llm, db_path=enterprise_db, max_retries=2)

    assert out["results"] == [] and out["citations"] == []
    assert len(out["attempts"]) == 3 and "3 attempts" in out["error"]


def test_aggregate_falls_back_to_table_level_citation(enterprise_db, fake_llm):
    llm = fake_llm("SELECT SUM(net_inr) AS total FROM payouts WHERE status = 'APPROVED'")
    out = query_database("Total approved payout amount?", llm=llm, db_path=enterprise_db)

    assert out["rows"] == [{"total": 685000.0}]
    assert out["results"] == ["total=685000.0"]
    assert out["citations"] == ["[SQL: payouts:*]"]


def test_key_less_table_cites_rowid(enterprise_db, fake_llm):
    llm = fake_llm("SELECT rowid AS audit_notes__rowid, note FROM audit_notes WHERE note LIKE '%duplicate%'")
    out = query_database("Any duplicate invoice notes?", llm=llm, db_path=enterprise_db)
    assert out["citations"] == ["[SQL: audit_notes:2]"]


def test_left_join_without_match_skips_null_key(enterprise_db, fake_llm):
    llm = fake_llm(
        "SELECT p.payout_id AS payouts__payout_id, e.emp_id AS employees__emp_id "
        "FROM payouts p LEFT JOIN employees e ON e.emp_id = p.approved_by WHERE p.payout_id = 'PAY-0002'"
    )
    out = query_database("x", llm=llm, db_path=enterprise_db)
    assert out["citations"] == ["[SQL: payouts:PAY-0002]", "[SQL: employees:*]"]


def test_plain_function_works_as_llm(enterprise_db):
    out = query_database("count", llm=lambda system, prompt: "SELECT COUNT(*) AS n FROM payouts",
                         db_path=enterprise_db)
    assert out["results"] == ["n=3"]


def test_missing_database_returns_error_dict(tmp_path, fake_llm):
    out = query_database("x", llm=fake_llm("SELECT 1"), db_path=tmp_path / "nope.db")
    assert out["results"] == [] and "Database not found" in out["error"]


def test_missing_api_key_returns_error_dict(enterprise_db, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    out = query_database("x", db_path=enterprise_db)
    assert out["results"] == [] and "GEMINI_API_KEY" in out["error"]
