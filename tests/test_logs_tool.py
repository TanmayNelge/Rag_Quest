import pytest

from tools.logs import search_logs


def test_failed_logins_for_emp_on_date_with_citations(logs_dir):
    out = search_logs(emp_id="EMP-027", action="login", keywords=["fail"], date="2026-11-17",
                      logs_dir=logs_dir)
    assert out["error"] is None
    assert out["citations"] == ["[LOG: auth.log:1]", "[LOG: events.csv:2]"]
    assert out["filters"] == {"emp_id": "EMP-027", "action": "login", "keywords": ["fail"],
                              "date": "2026-11-17"}


def test_follows_the_team_shape_and_results_align_with_citations(logs_dir):
    out = search_logs(emp_id="EMP-027", logs_dir=logs_dir)
    assert all(isinstance(r, str) for r in out["results"])
    assert all(isinstance(c, str) for c in out["citations"])
    assert len(out["results"]) == len(out["citations"]) == len(out["events"])
    first = out["results"][0]
    assert first.startswith("2026-11-17T09:15:02 | emp_id=EMP-027 | ip=10.1.2.3 | action=LOGIN_FAILED | ")
    assert first.endswith("Failed login for EMP-027 from 10.1.2.3")


def test_csv_hit_cites_the_physical_line(logs_dir):
    out = search_logs(ip="172.16.0.5", logs_dir=logs_dir)
    assert out["citations"] == ["[LOG: events.csv:3]"]


def test_no_matches_is_not_an_error(logs_dir):
    out = search_logs(emp_id="EMP-999", logs_dir=logs_dir)
    assert out["results"] == [] and out["citations"] == [] and out["error"] is None


def test_missing_logs_dir_returns_error_dict(tmp_path):
    out = search_logs(emp_id="EMP-027", logs_dir=tmp_path / "nope")
    assert out["results"] == [] and "Logs directory not found" in out["error"]


def test_truncation_flag(logs_dir):
    out = search_logs(limit=2, logs_dir=logs_dir)
    assert len(out["results"]) == 2 and out["truncated"] is True


# ---------- ask_logs ----------
from tools import logs as logs_module          # noqa: E402
from tools._llm import LLMError                # noqa: E402
from tools.logs import ask_logs                # noqa: E402

QUESTION = "Failed logins for EMP-027 on 2026-11-17"


def test_ask_logs_llm_filters(logs_dir, fake_llm):
    llm = fake_llm('```json\n{"emp_id": "EMP-027", "action": "login", "keywords": ["fail"], '
                   '"date": "2026-11-17"}\n```')
    out = ask_logs(QUESTION, llm=llm, logs_dir=logs_dir)
    assert out["citations"] == ["[LOG: auth.log:1]", "[LOG: events.csv:2]"]
    assert out["filter_source"] == "llm+regex" and out["llm_error"] is None
    assert out["question"] == QUESTION


def test_regex_overrides_hallucinated_ids_and_dates(logs_dir, fake_llm):
    llm = fake_llm('{"emp_id": "EMP-999", "action": "login", "keywords": ["fail"], "date": "2026-01-01"}')
    out = ask_logs(QUESTION, llm=llm, logs_dir=logs_dir)
    assert out["filters"]["emp_id"] == "EMP-027" and out["filters"]["date"] == "2026-11-17"
    assert len(out["citations"]) == 2


def test_invalid_llm_json_falls_back_to_regex_only(logs_dir, fake_llm):
    out = ask_logs(QUESTION, llm=fake_llm("sorry, I can't do that"), logs_dir=logs_dir)
    assert out["filter_source"] == "regex"
    assert out["filters"] == {"emp_id": "EMP-027", "date": "2026-11-17"}
    assert len(out["citations"]) == 4          # every EMP-027 line that day, not only failures


def test_no_api_key_means_regex_only_and_reports_why(logs_dir, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    out = ask_logs("What did EMP-012 do on 2026-11-17?", logs_dir=logs_dir)
    assert out["filter_source"] == "regex" and "GEMINI_API_KEY" in out["llm_error"]
    assert out["citations"] == ["[LOG: auth.log:4]"]


def test_llm_call_failure_is_survivable(logs_dir):
    def broken(system, prompt):
        raise LLMError("network down")

    out = ask_logs(QUESTION, llm=broken, logs_dir=logs_dir)
    assert out["error"] is None and out["llm_error"] == "network down"
    assert out["filter_source"] == "regex"


def test_two_dates_become_a_range(logs_dir, fake_llm):
    out = ask_logs("EMP-027 activity between 2026-11-17 and 2026-11-18", llm=fake_llm("{}"),
                   logs_dir=logs_dir)
    assert out["filters"]["start"] == "2026-11-17" and out["filters"]["end"] == "2026-11-18"
    assert len(out["citations"]) == 5
