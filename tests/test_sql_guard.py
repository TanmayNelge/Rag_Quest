import pytest

from tools.sql_guard import SQLGuardError, run_readonly, validate_select


def test_select_returns_rows_and_tables(enterprise_db):
    out = run_readonly(enterprise_db, "SELECT payout_id, net_inr FROM payouts ORDER BY payout_id")
    assert [r["payout_id"] for r in out.rows] == ["PAY-0001", "PAY-0002", "PAY-0003"]
    assert out.columns == ["payout_id", "net_inr"]
    assert out.tables_read == {"payouts"}
    assert out.truncated is False


def test_cte_and_trailing_semicolon_allowed(enterprise_db):
    out = run_readonly(enterprise_db, "WITH x AS (SELECT * FROM payouts) SELECT COUNT(*) AS n FROM x;")
    assert out.rows == [{"n": 3}]


def test_trailing_line_comment_does_not_break_wrapper(enterprise_db):
    assert run_readonly(enterprise_db, "SELECT 1 AS one -- just a comment").rows == [{"one": 1}]


def test_row_limit_and_truncated_flag(enterprise_db):
    out = run_readonly(enterprise_db, "SELECT * FROM payouts", row_limit=2)
    assert len(out.rows) == 2
    assert out.truncated is True


@pytest.mark.parametrize("sql", [
    "DROP TABLE payouts",
    "DELETE FROM payouts",
    "UPDATE payouts SET net_inr = 0",
    "INSERT INTO payouts (payout_id) VALUES ('X')",
    "PRAGMA table_info(payouts)",
    "ATTACH DATABASE 'x.db' AS x",
    "",
])
def test_non_select_rejected(enterprise_db, sql):
    with pytest.raises(SQLGuardError):
        run_readonly(enterprise_db, sql)


def test_multiple_statements_rejected_and_data_untouched(enterprise_db):
    with pytest.raises(SQLGuardError):
        run_readonly(enterprise_db, "SELECT 1; DROP TABLE payouts")
    assert run_readonly(enterprise_db, "SELECT COUNT(*) AS n FROM payouts").rows == [{"n": 3}]


def test_sqlite_internals_blocked(enterprise_db):
    with pytest.raises(SQLGuardError):
        run_readonly(enterprise_db, "SELECT * FROM sqlite_master")


def test_unknown_column_is_a_guard_error_for_retry(enterprise_db):
    with pytest.raises(SQLGuardError, match="no such column"):
        run_readonly(enterprise_db, "SELECT nope FROM payouts")


def test_timeout_aborts_runaway_query(enterprise_db):
    runaway = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
               "SELECT COUNT(*) FROM c")
    with pytest.raises(SQLGuardError, match="time limit"):
        run_readonly(enterprise_db, runaway, timeout=0.2)


def test_missing_db_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_readonly(tmp_path / "nope.db", "SELECT 1")


def test_validate_select_ignores_leading_comment():
    assert validate_select("-- hi\nSELECT 1") == "-- hi\nSELECT 1"
