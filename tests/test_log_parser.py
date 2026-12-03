import json

from tools.log_parser import (
    normalize_emp_id,
    normalize_timestamp,
    parse_directory,
    parse_file,
)

AUTH_LOG = """\
2026-11-17 09:15:02 WARN auth Failed login for EMP-027 from 10.1.2.3

2026-11-17 09:16:40 INFO auth Login success for EMP-027 from 10.1.2.3
2026-11-17T11:00:00Z WARN auth action=approve emp_id=EMP-012 creator_id=EMP-007 ip=10.9.9.9 payout=PAY-0001
"""

EVENTS_CSV = """\
timestamp,user_id,source_ip,event,details
2026-11-17 10:00:00,emp_027,172.16.0.4,LOGIN_FAILED,bad password
2026-11-18 10:05:00,EMP-031,172.16.0.5,payout_approved,PAY-0003
"""

AUDIT_ARRAY = """\
[
  {"ts": "2026-11-17T12:30:00+05:30",
   "user": {"id": "EMP-027"},
   "ip_address": "192.168.1.7",
   "action": "Export Report"},
  {"ts": 1795000000, "emp_id": "EMP-031", "event_type": "login"}
]
"""

AUDIT_JSONL = (
    '{"timestamp": "2026-11-17 13:00:00", "employee_id": "EMP-027", "action": "download"}\n'
    "not json at all EMP-099\n"
)


def write(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_text_log_line_numbers_skip_blanks_but_stay_exact(tmp_path):
    events = parse_file(write(tmp_path, "auth.log", AUTH_LOG))
    assert [e.line_number for e in events] == [1, 3, 4]

    failed = events[0]
    assert failed.filename == "auth.log"
    assert failed.timestamp == "2026-11-17T09:15:02"
    assert failed.emp_id == "EMP-027"
    assert failed.ip == "10.1.2.3"
    assert failed.action == "LOGIN_FAILED"
    assert events[1].action == "LOGIN"

    kv = events[2]
    assert (kv.action, kv.emp_id, kv.creator_id, kv.ip) == ("APPROVE", "EMP-012", "EMP-007", "10.9.9.9")
    assert kv.timestamp == "2026-11-17T11:00:00"


def test_csv_line_numbers_include_header_and_columns_are_mapped(tmp_path):
    events = parse_file(write(tmp_path, "events.csv", EVENTS_CSV))
    assert [e.line_number for e in events] == [2, 3]
    first = events[0]
    assert (first.emp_id, first.ip, first.action) == ("EMP-027", "172.16.0.4", "LOGIN_FAILED")
    assert first.raw_text.startswith("2026-11-17 10:00:00")
    assert events[1].action == "PAYOUT_APPROVED"


def test_json_array_reports_the_line_each_record_starts_on(tmp_path):
    events = parse_file(write(tmp_path, "audit.json", AUDIT_ARRAY))
    assert [e.line_number for e in events] == [2, 6]
    first, second = events
    assert first.emp_id == "EMP-027"  # from nested user.id
    assert first.ip == "192.168.1.7"
    assert first.action == "EXPORT_REPORT"
    assert first.timestamp == "2026-11-17T12:30:00"
    assert second.timestamp == normalize_timestamp(1795000000)


def test_jsonl_keeps_invalid_lines_with_regex_fallback(tmp_path):
    events = parse_file(write(tmp_path, "audit.jsonl", AUDIT_JSONL))
    assert [e.line_number for e in events] == [1, 2]
    assert events[0].action == "DOWNLOAD"
    assert events[1].emp_id == "EMP-099"
    assert events[1].raw_text == "not json at all EMP-099"


def test_parse_directory_uses_relative_filenames(tmp_path):
    (tmp_path / "sub").mkdir()
    write(tmp_path, "auth.log", AUTH_LOG)
    write(tmp_path / "sub", "events.csv", EVENTS_CSV)
    write(tmp_path, "ignored.bin", "xx")
    names = {e.filename for e in parse_directory(tmp_path)}
    assert names == {"auth.log", "sub/events.csv"}


def test_normalizers():
    assert normalize_emp_id("emp_27") == "EMP-27"
    assert normalize_emp_id("jdoe") == "JDOE"
    assert normalize_timestamp("17/11/2026") is None
    assert json.dumps(normalize_timestamp("2026-11-17 09:15:02,123")) == '"2026-11-17T09:15:02"'
