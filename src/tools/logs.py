"""
Phase 3 - Logs tool for the MWI RAG agent.

Every log line (.log / .csv / .json) under data/mwi_dataset/logs is parsed into one row of
an in-memory table:
    filename, line_number, timestamp, emp_id, creator_id, ip, action, raw_text
and returned WITH a citation pointing at the exact line:
    [LOG: auth.log:42]

Filtering is deterministic and parameterised (no LLM-written SQL here). The table is rebuilt
automatically when a log file changes.

Usage:
    python src/tools/logs.py                       # parse report: how much of each file was understood
    python src/tools/logs.py --emp EMP-027 --date 2026-11-17 --action login --kw fail
    python src/tools/logs.py --ask "Failed logins for EMP-027 on 2026-11-17"

Import from the agent:
    from tools.logs import search_logs
    out = search_logs(emp_id="EMP-027", action="login", keywords=["fail"], date="2026-11-17")
    # -> {"results": ["2026-11-17T09:15:02 | emp_id=EMP-027 | ... | <raw line>", ...],
    #     "citations": ["[LOG: auth.log:1]", ...],     # results[i] <-> citations[i], 1:1
    #     ...extras: events, filters, truncated, error}

    from tools.logs import ask_logs      # same shape; the question is turned into filters first
    out = ask_logs("Failed logins for EMP-027 on 2026-11-17")
"""

import json
import re
import sqlite3
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Make `config` and the sibling `tools.*` modules importable.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import LOGS_DIR                                                   # noqa: E402
from tools._llm import LLMError, call_llm, get_default_llm                      # noqa: E402
from tools.log_parser import iter_log_files, normalize_emp_id, parse_directory  # noqa: E402

_SCHEMA = """
CREATE TABLE log_events (
    filename    TEXT NOT NULL,
    line_number INTEGER NOT NULL,
    timestamp   TEXT,
    emp_id      TEXT,
    creator_id  TEXT,
    ip          TEXT,
    action      TEXT,
    raw_text    TEXT NOT NULL
);
CREATE INDEX idx_log_emp ON log_events(emp_id);
CREATE INDEX idx_log_ts  ON log_events(timestamp);
"""

_COLUMNS = "filename, line_number, timestamp, emp_id, creator_id, ip, action, raw_text"


# --------------------------------------------------------------------------
# 1. FILTERS
# --------------------------------------------------------------------------

@dataclass
class LogFilters:
    emp_id: str | None = None
    creator_id: str | None = None
    ip: str | None = None
    action: str | None = None                          # case-insensitive substring, e.g. "login"
    keywords: list[str] = field(default_factory=list)  # every keyword must appear in raw_text
    date: str | None = None                            # YYYY-MM-DD (a single day)
    start: str | None = None                           # YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS (inclusive)
    end: str | None = None                             # same; a bare date includes that whole day

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v not in (None, [], "")}


def _like(term: str) -> str:
    escaped = term.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _build_query(filters: LogFilters, limit: int):
    where: list[str] = []
    params: list[Any] = []

    if filters.emp_id:
        where.append("emp_id = ?")
        params.append(normalize_emp_id(filters.emp_id))
    if filters.creator_id:
        where.append("creator_id = ?")
        params.append(normalize_emp_id(filters.creator_id))
    if filters.ip:
        where.append("ip = ?")
        params.append(filters.ip.strip())
    if filters.action:
        where.append("LOWER(action) LIKE ? ESCAPE '\\'")
        params.append(_like(filters.action))
    for keyword in filters.keywords:
        where.append("LOWER(raw_text) LIKE ? ESCAPE '\\'")
        params.append(_like(keyword))
    if filters.date:
        where.append("substr(timestamp, 1, 10) = ?")
        params.append(filters.date[:10])
    for value, op in ((filters.start, ">="), (filters.end, "<=")):
        if not value:
            continue
        if len(value) == 10:          # bare date -> compare on the date part
            where.append(f"substr(timestamp, 1, 10) {op} ?")
        else:
            where.append(f"timestamp {op} ?")
        params.append(value)

    sql = f"SELECT {_COLUMNS} FROM log_events"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY timestamp IS NULL, timestamp, filename, line_number LIMIT ?"
    params.append(int(limit) + 1)
    return sql, params


# --------------------------------------------------------------------------
# 2. THE IN-MEMORY LOG TABLE
# --------------------------------------------------------------------------

class LogStore:
    """Parses a logs directory into an in-memory SQLite table; re-parses when files change."""

    def __init__(self, logs_dir):
        self.logs_dir = Path(logs_dir)
        self._conn: sqlite3.Connection | None = None
        self._signature = None
        self._lock = threading.Lock()      # Streamlit runs scripts in worker threads

    def _current_signature(self):
        files = iter_log_files(self.logs_dir)
        return tuple((f.relative_to(self.logs_dir).as_posix(), f.stat().st_mtime_ns, f.stat().st_size)
                     for f in files)

    def ensure_fresh(self) -> None:
        if not self.logs_dir.is_dir():
            raise FileNotFoundError(f"Logs directory not found: {self.logs_dir}")
        signature = self._current_signature()
        with self._lock:
            if self._conn is not None and signature == self._signature:
                return
            events = parse_directory(self.logs_dir)
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.executescript(_SCHEMA)
            conn.executemany(
                f"INSERT INTO log_events ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [(e.filename, e.line_number, e.timestamp, e.emp_id, e.creator_id, e.ip, e.action, e.raw_text)
                 for e in events],
            )
            conn.commit()
            if self._conn is not None:
                self._conn.close()
            self._conn, self._signature = conn, signature

    def query(self, filters: LogFilters, limit: int = 50):
        """Parameterised filter query. Returns (rows, truncated)."""
        self.ensure_fresh()
        sql, params = _build_query(filters, limit)
        with self._lock:
            fetched = [dict(r) for r in self._conn.execute(sql, params)]
        return fetched[:limit], len(fetched) > limit

    def coverage(self) -> list[dict[str, Any]]:
        """Per file: how many lines were parsed and how many got each field. Use it to spot
        a log format the parser does not understand yet."""
        self.ensure_fresh()
        with self._lock:
            rows = self._conn.execute(
                "SELECT filename, COUNT(*) AS lines, SUM(timestamp IS NOT NULL) AS timestamp, "
                "SUM(emp_id IS NOT NULL) AS emp_id, SUM(creator_id IS NOT NULL) AS creator_id, "
                "SUM(ip IS NOT NULL) AS ip, SUM(action IS NOT NULL) AS action "
                "FROM log_events GROUP BY filename ORDER BY filename"
            ).fetchall()
        return [dict(r) for r in rows]

    def top_actions(self, n: int = 15) -> list[tuple[str, int]]:
        self.ensure_fresh()
        with self._lock:
            rows = self._conn.execute(
                "SELECT action, COUNT(*) AS n FROM log_events WHERE action IS NOT NULL "
                "GROUP BY action ORDER BY n DESC LIMIT ?", (n,)).fetchall()
        return [(r["action"], r["n"]) for r in rows]


_stores: dict[str, LogStore] = {}


def get_store(logs_dir=None) -> LogStore:
    """One cached LogStore per logs directory."""
    root = Path(logs_dir) if logs_dir else Path(LOGS_DIR)
    key = str(root.resolve())
    if key not in _stores:
        _stores[key] = LogStore(root)
    return _stores[key]


# --------------------------------------------------------------------------
# 3. PUBLIC API  -  the shape the whole team agreed on
# --------------------------------------------------------------------------

def _event_text(e: dict) -> str:
    """One readable line per event: parsed fields first, then the raw line."""
    parts = [e["timestamp"] or "no-timestamp"]
    for key in ("emp_id", "creator_id", "ip", "action"):
        if e[key]:
            parts.append(f"{key}={e[key]}")
    parts.append(e["raw_text"])
    return " | ".join(parts)


def _error(message: str, filters: LogFilters) -> dict:
    return {"results": [], "citations": [], "events": [], "filters": filters.to_dict(),
            "truncated": False, "error": message}


def search_logs(emp_id=None, creator_id=None, ip=None, action=None, keywords=None,
                date=None, start=None, end=None, limit=50, logs_dir=None) -> dict:
    """Return {"results": [line text...], "citations": ["[LOG: file:line]", ...], ...extras}.

    results[i] and citations[i] describe the same log line. Never raises for a missing
    logs directory: check `error`. With no filters it returns the first `limit` lines.
    """
    filters = LogFilters(emp_id=emp_id, creator_id=creator_id, ip=ip, action=action,
                         keywords=[k for k in (keywords or []) if k], date=date, start=start, end=end)
    try:
        events, truncated = get_store(logs_dir).query(filters, limit=limit)
    except FileNotFoundError as exc:
        return _error(str(exc), filters)

    return {
        "results": [_event_text(e) for e in events],
        "citations": [f"[LOG: {e['filename']}:{e['line_number']}]" for e in events],
        "events": events,
        "filters": filters.to_dict(),
        "truncated": truncated,
        "error": None,
    }


# --------------------------------------------------------------------------
# 4. NATURAL-LANGUAGE FRONT DOOR
# --------------------------------------------------------------------------

FILTER_SYSTEM_PROMPT = """Extract log-search filters from the user's question.
Reply with ONLY a JSON object with exactly these keys (null when not mentioned):
  emp_id, creator_id, ip, action, keywords, date, start, end
- action: ONE short lowercase word for the event type, e.g. "login", "approve", "export"
- keywords: lowercase words that must appear in the log line, e.g. ["fail"] for failed/failure
- date: YYYY-MM-DD for a single day; use start/end (YYYY-MM-DD) for a range
Never invent values that are not in the question."""

_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_EMP_TOKEN_RE = re.compile(r"\bEMP[-_]?\d+\b", re.I)
_IP_TOKEN_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_SCALAR_KEYS = ("emp_id", "creator_id", "ip", "action", "date", "start", "end")


def _regex_filters(question: str) -> dict[str, Any]:
    """Exact tokens (ids, dates, IPs) are taken by regex - never trusted to the LLM."""
    found: dict[str, Any] = {}
    emps = {normalize_emp_id(m.group(0)) for m in _EMP_TOKEN_RE.finditer(question)}
    if len(emps) == 1:
        found["emp_id"] = emps.pop()
    dates = sorted(set(_DATE_RE.findall(question)))
    if len(dates) == 1:
        found["date"] = dates[0]
    elif len(dates) == 2:
        found["start"], found["end"] = dates
    ips = set(_IP_TOKEN_RE.findall(question))
    if len(ips) == 1:
        found["ip"] = ips.pop()
    return found


def _parse_llm_filters(text: str) -> dict[str, Any]:
    start, end = (text or "").find("{"), (text or "").rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        raw = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return {}
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, Any] = {}
    for key in _SCALAR_KEYS:
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            cleaned[key] = value.strip()
    keywords = raw.get("keywords")
    if isinstance(keywords, str):
        keywords = [keywords]
    if isinstance(keywords, list):
        cleaned["keywords"] = [str(k).strip().lower() for k in keywords if str(k).strip()]
    return cleaned


def ask_logs(question: str, llm=None, limit=50, logs_dir=None) -> dict:
    """Question -> filters (LLM + regex) -> search_logs. Same return shape as search_logs, plus
    `question`, `filter_source` ("llm+regex" or "regex") and `llm_error` when the LLM was skipped.

    If no LLM is configured (no API key) or the call fails, it still works with the regex
    filters only (employee id / date / IP) - it just can't narrow by event type.
    """
    llm_filters: dict[str, Any] = {}
    llm_error = None
    try:
        llm = llm or get_default_llm()
        llm_filters = _parse_llm_filters(call_llm(llm, FILTER_SYSTEM_PROMPT, f"QUESTION: {question}"))
    except LLMError as exc:
        llm_error = str(exc)

    filters = {**llm_filters, **_regex_filters(question)}      # regex wins on exact tokens
    out = search_logs(limit=limit, logs_dir=logs_dir, **filters)
    out["question"] = question
    out["filter_source"] = "llm+regex" if llm_filters else "regex"
    out["llm_error"] = llm_error
    return out


def _print_stats(logs_dir=None) -> None:
    store = get_store(logs_dir)
    store.ensure_fresh()
    print(f"Logs directory: {store.logs_dir}\n")
    print(f"{'file':<32}{'lines':>7}{'time':>7}{'emp':>7}{'creator':>9}{'ip':>7}{'action':>8}")
    for c in store.coverage():
        print(f"{c['filename']:<32}{c['lines']:>7}{c['timestamp']:>7}{c['emp_id']:>7}"
              f"{c['creator_id']:>9}{c['ip']:>7}{c['action']:>8}")
    print("\nMost common actions:", ", ".join(f"{a} ({n})" for a, n in store.top_actions()) or "(none)")


def _print_search(out: dict) -> None:
    if out["error"]:
        print(f"ERROR: {out['error']}")
        return
    print(f"Filters: {out['filters'] or '(none)'}")
    for text, cite in zip(out["results"], out["citations"]):
        print(f"\n{cite}\n  {text[:300]}")
    print(f"\n{len(out['results'])} line(s){' (truncated)' if out['truncated'] else ''}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Search the parsed logs (no LLM).")
    parser.add_argument("--emp")
    parser.add_argument("--creator")
    parser.add_argument("--ip")
    parser.add_argument("--action", help="substring of the action, e.g. login")
    parser.add_argument("--kw", action="append", default=[], help="keyword that must appear (repeatable)")
    parser.add_argument("--date", help="YYYY-MM-DD")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--ask", help="natural-language question, e.g. 'Failed logins for EMP-027 on 2026-11-17'")
    args = parser.parse_args()

    if args.ask:
        result = ask_logs(args.ask, limit=args.limit)
        print(f"Question: {args.ask}   (filters from: {result['filter_source']})")
        if result["llm_error"]:
            print(f"Note: LLM skipped - {result['llm_error']}")
        _print_search(result)
    elif not any([args.emp, args.creator, args.ip, args.action, args.kw, args.date, args.start, args.end]):
        _print_stats()
    else:
        _print_search(search_logs(emp_id=args.emp, creator_id=args.creator, ip=args.ip, action=args.action,
                                  keywords=args.kw, date=args.date, start=args.start, end=args.end,
                                  limit=args.limit))
