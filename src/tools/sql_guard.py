"""Read-only SQL execution for LLM-written queries (used by the Phase 1 database tool).

The model's SQL is untrusted input, so it is locked down in layers:
  1. file opened with mode=ro + PRAGMA query_only
  2. SQLite authorizer allow-lists SELECT/READ/FUNCTION only (blocks INSERT, UPDATE,
     DELETE, DDL, PRAGMA, ATTACH, ...) and blocks sqlite_* internals
  3. first keyword must be SELECT / WITH, and only one statement is allowed
  4. hard row cap by wrapping in `SELECT * FROM (...) LIMIT n`
  5. wall-clock timeout via a progress handler
"""

import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_ROW_LIMIT = int(os.getenv("SQL_ROW_LIMIT", "50"))
DEFAULT_TIMEOUT_S = float(os.getenv("SQL_TIMEOUT_SECONDS", "5"))

# SQLite C-API authorizer action codes (stable across versions)
_SQLITE_READ = 20
_SQLITE_SELECT = 21
_SQLITE_FUNCTION = 31
_SQLITE_RECURSIVE = 33

_COMMENTS_RE = re.compile(r"(--[^\n]*)|(/\*.*?\*/)", re.S)
_FIRST_KEYWORD_RE = re.compile(r"^\s*(select|with)\b", re.I)


class SQLGuardError(ValueError):
    """The query was rejected or failed a guardrail (safe to feed back to the LLM)."""


@dataclass
class QueryOutcome:
    sql: str                       # the validated SQL the model wrote
    columns: list[str]
    rows: list[dict[str, Any]]
    tables_read: set[str] = field(default_factory=set)
    truncated: bool = False


def connect_readonly(db_path) -> sqlite3.Connection:
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Database not found: {path}")
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def validate_select(sql: str) -> str:
    """Return cleaned SQL (no trailing semicolons) or raise SQLGuardError."""
    cleaned = (sql or "").strip().rstrip(";").strip()
    if not cleaned:
        raise SQLGuardError("Empty SQL.")
    if not _FIRST_KEYWORD_RE.match(_COMMENTS_RE.sub(" ", cleaned)):
        raise SQLGuardError("Only a single read-only SELECT (or WITH ... SELECT) is allowed.")
    return cleaned


def run_readonly(db_path, sql: str, *, row_limit: int | None = None,
                 timeout: float | None = None) -> QueryOutcome:
    row_limit = DEFAULT_ROW_LIMIT if row_limit is None else row_limit
    timeout = DEFAULT_TIMEOUT_S if timeout is None else timeout
    cleaned = validate_select(sql)
    wrapped = f"SELECT * FROM (\n{cleaned}\n) LIMIT {int(row_limit) + 1}"

    tables_read: set[str] = set()

    def authorizer(action, arg1, arg2, dbname, source):
        if action == _SQLITE_READ:
            if str(arg1).lower().startswith("sqlite_"):
                return sqlite3.SQLITE_DENY
            tables_read.add(arg1)
            return sqlite3.SQLITE_OK
        if action == _SQLITE_FUNCTION:
            return sqlite3.SQLITE_DENY if str(arg2).lower() == "load_extension" else sqlite3.SQLITE_OK
        if action in (_SQLITE_SELECT, _SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    conn = connect_readonly(db_path)
    try:
        conn.set_authorizer(authorizer)   # set after PRAGMA query_only (PRAGMA is denied)
        deadline = time.monotonic() + timeout
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        try:
            cursor = conn.execute(wrapped)
            fetched = cursor.fetchall()
            columns = [d[0] for d in cursor.description or []]
        except sqlite3.ProgrammingError as exc:      # e.g. "only one statement at a time"
            raise SQLGuardError(str(exc)) from exc
        except sqlite3.DatabaseError as exc:
            msg = str(exc)
            if "interrupted" in msg:
                raise SQLGuardError(f"Query exceeded the {timeout:g}s time limit.") from exc
            if "not authorized" in msg:
                raise SQLGuardError("Query touches something that is not allowed (read-only SELECTs only).") from exc
            raise SQLGuardError(msg) from exc
    finally:
        conn.close()

    truncated = len(fetched) > row_limit
    rows = [dict(r) for r in fetched[:row_limit]]
    return QueryOutcome(cleaned, columns, rows, tables_read, truncated)
