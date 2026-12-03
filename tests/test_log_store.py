import os
import time

import pytest

from tools.logs import LogFilters, LogStore, get_store


@pytest.fixture
def store(logs_dir):
    return LogStore(logs_dir)


def test_builds_one_row_per_line(store):
    rows, truncated = store.query(LogFilters(), limit=100)
    assert len(rows) == 7 and not truncated


def test_filter_by_employee_and_date(store):
    rows, _ = store.query(LogFilters(emp_id="emp_027", date="2026-11-17"))
    assert [(r["filename"], r["line_number"]) for r in rows] == [
        ("auth.log", 1), ("auth.log", 2), ("events.csv", 2), ("audit.json", 2),
    ]
    assert {r["emp_id"] for r in rows} == {"EMP-027"}


def test_keywords_action_ip_and_ranges(store):
    failed, _ = store.query(LogFilters(emp_id="EMP-027", action="login", keywords=["fail"], date="2026-11-17"))
    assert [(r["filename"], r["line_number"]) for r in failed] == [("auth.log", 1), ("events.csv", 2)]

    by_ip, _ = store.query(LogFilters(ip="10.9.9.9"))
    assert [r["emp_id"] for r in by_ip] == ["EMP-012"]

    ranged, _ = store.query(LogFilters(start="2026-11-18", end="2026-11-18"))
    assert [r["line_number"] for r in ranged] == [3]

    timed, _ = store.query(LogFilters(start="2026-11-17T10:00:00", end="2026-11-17T10:30:00"))
    assert {r["filename"] for r in timed} == {"events.csv"}


def test_like_wildcards_in_keywords_are_escaped(store):
    assert store.query(LogFilters(keywords=["%"]))[0] == []      # no literal '%' in the data
    underscore_rows, _ = store.query(LogFilters(keywords=["_"]), limit=100)
    # '_' must match a literal underscore only (an unescaped LIKE wildcard would match all 7 lines)
    assert len(underscore_rows) == 3
    assert all("_" in r["raw_text"] for r in underscore_rows)


def test_limit_sets_truncated(store):
    rows, truncated = store.query(LogFilters(), limit=3)
    assert len(rows) == 3 and truncated


def test_table_is_rebuilt_when_a_log_file_changes(logs_dir, store):
    assert len(store.query(LogFilters(), limit=100)[0]) == 7
    path = logs_dir / "auth.log"
    path.write_text("2026-11-19 01:00:00 INFO auth Login success for EMP-001 from 1.1.1.1\n")
    os.utime(path, (time.time() + 5, time.time() + 5))
    rows, _ = store.query(LogFilters(), limit=100)
    assert len(rows) == 4 and "EMP-001" in {r["emp_id"] for r in rows}


def test_coverage_and_top_actions(store):
    cov = {c["filename"]: c for c in store.coverage()}
    assert cov["auth.log"]["lines"] == 4 and cov["auth.log"]["emp_id"] == 4
    assert cov["events.csv"]["ip"] == 2
    assert ("LOGIN_FAILED", 4) in store.top_actions()


def test_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        LogStore(tmp_path / "nope").query(LogFilters())


def test_get_store_is_cached_per_directory(logs_dir):
    assert get_store(logs_dir) is get_store(logs_dir)
