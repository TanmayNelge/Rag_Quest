"""Parse .log / .csv / .json(l) files into uniform LogEvent rows with exact line numbers.

Every event keeps (filename, line_number) so it can be cited as [LOG: file:line].
Parsing is deliberately tolerant: explicit fields win, regexes fill the gaps, and
nothing is dropped - unparsed fields are simply NULL while raw_text is always kept.
"""
from __future__ import annotations

import csv
import ipaddress
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SUPPORTED_SUFFIXES = {".log", ".txt", ".csv", ".json", ".jsonl", ".ndjson"}

_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})")
_EMP_RE = re.compile(r"\bEMP[-_]?(\d+)\b", re.I)
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_KV_RE = re.compile(r'(\w+)=("[^"]*"|\S+)')

# key aliases (lower-case) for CSV / JSON / key=value fields
_ALIASES = {
    "timestamp": ["timestamp", "time", "ts", "datetime", "date_time", "@timestamp", "event_time", "date"],
    "emp_id": ["emp_id", "employee_id", "empid", "employee", "user_id", "userid", "user", "username", "actor"],
    "creator_id": ["creator_id", "created_by", "creator", "owner_id"],
    "ip": ["ip", "ip_address", "src_ip", "source_ip", "client_ip", "remote_addr", "remote_ip"],
    "action": ["action", "event", "event_type", "activity", "operation", "event_name"],
}

# first match wins - order matters. Tune these once real log vocab is known.
_ACTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"fail\w*\s+(?:login|logon|sign[- ]?in|auth\w*)|(?:login|logon|auth\w*)[_ ]fail\w*|invalid (?:password|credentials)", re.I), "LOGIN_FAILED"),
    (re.compile(r"access denied|unauthori[sz]ed|forbidden", re.I), "ACCESS_DENIED"),
    (re.compile(r"log[- ]?out|log[- ]?off|sign[- ]?out", re.I), "LOGOUT"),
    (re.compile(r"\blog[- ]?in\b|\blogon\b|sign[- ]?in", re.I), "LOGIN"),
    (re.compile(r"approv\w*", re.I), "APPROVE"),
    (re.compile(r"reject\w*|declin\w*", re.I), "REJECT"),
    (re.compile(r"\bcreat\w*", re.I), "CREATE"),
    (re.compile(r"\bupdat\w*|\bmodif\w*|\bedit\w*|\bchang\w*", re.I), "UPDATE"),
    (re.compile(r"\bdelet\w*|\bremov\w*", re.I), "DELETE"),
    (re.compile(r"\bexport\w*|\bdownload\w*", re.I), "EXPORT"),
]


@dataclass
class LogEvent:
    filename: str
    line_number: int
    timestamp: str | None
    emp_id: str | None
    creator_id: str | None
    ip: str | None
    action: str | None
    raw_text: str


# ---------- field normalisers ----------

def normalize_timestamp(value: Any) -> str | None:
    """-> 'YYYY-MM-DDTHH:MM:SS' (wall-clock as written; timezone suffix is dropped)."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = value / 1000 if value > 1e11 else value  # epoch ms or s
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        except (OverflowError, OSError, ValueError):
            return None
    match = _TS_RE.search(str(value))
    return f"{match.group(1)}T{match.group(2)}" if match else None


def normalize_emp_id(value: Any) -> str | None:
    if value is None or value == "":
        return None
    text = str(value).strip()
    match = _EMP_RE.search(text)
    return f"EMP-{match.group(1)}" if match else text.upper()


def _first_valid_ip(text: str) -> str | None:
    for candidate in _IP_RE.findall(text):
        try:
            ipaddress.ip_address(candidate)
            return candidate
        except ValueError:
            continue
    return None


def _normalize_ip(value: Any) -> str | None:
    if value is None or value == "":
        return None
    text = str(value).strip()
    return _first_valid_ip(text) or text


def normalize_action(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return re.sub(r"[^A-Z0-9]+", "_", str(value).strip().upper()).strip("_") or None


def infer_action(text: str) -> str | None:
    for pattern, label in _ACTION_PATTERNS:
        if pattern.search(text):
            return label
    return None


# ---------- record builders ----------

def _pick(fields: dict[str, Any], names: list[str]) -> Any:
    for name in names:
        value = fields.get(name)
        if value not in (None, ""):
            return value
    return None


def _build_event(filename: str, line_number: int, fields: dict[str, Any], raw_text: str) -> LogEvent:
    """fields: lower-cased key -> value from kv pairs / CSV columns / JSON keys."""
    timestamp = normalize_timestamp(_pick(fields, _ALIASES["timestamp"])) or normalize_timestamp(raw_text)

    emp_raw = _pick(fields, _ALIASES["emp_id"])
    emp_id = normalize_emp_id(emp_raw)
    if emp_id is None or not _EMP_RE.search(str(emp_raw or "")):
        # fall back to an EMP-123 style token anywhere in the line
        found = _EMP_RE.search(raw_text)
        emp_id = f"EMP-{found.group(1)}" if found else emp_id

    creator_raw = _pick(fields, _ALIASES["creator_id"])
    creator_id = normalize_emp_id(creator_raw) if creator_raw is not None else None

    ip = _normalize_ip(_pick(fields, _ALIASES["ip"])) or _first_valid_ip(raw_text)
    action = normalize_action(_pick(fields, _ALIASES["action"])) or infer_action(raw_text)

    return LogEvent(filename, line_number, timestamp, emp_id, creator_id, ip, action, raw_text)


def _lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield (1-based line number, line) for non-blank lines. Splits on \\n only so numbers match editors."""
    for number, line in enumerate(text.split("\n"), start=1):
        line = line.rstrip("\r")
        if line.strip():
            yield number, line


def _flatten(obj: dict[str, Any], out: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {} if out is None else out
    for key, value in obj.items():
        if isinstance(value, dict):
            _flatten(value, out)
        else:
            out.setdefault(str(key).lower(), value)
    return out


# ---------- per-format parsers ----------

def _parse_text_log(filename: str, text: str) -> Iterator[LogEvent]:
    for number, line in _lines(text):
        fields = {k.lower(): v.strip('"') for k, v in _KV_RE.findall(line)}
        yield _build_event(filename, number, fields, line.strip())


def _parse_csv(filename: str, text: str) -> Iterator[LogEvent]:
    # NOTE: one record per physical line (quoted multi-line fields are not supported)
    rows = _lines(text)
    header_row = next(rows, None)
    if header_row is None:
        return
    header = [h.strip().lower() for h in next(csv.reader([header_row[1]]))]
    for number, line in rows:
        values = next(csv.reader([line]))
        yield _build_event(filename, number, dict(zip(header, values)), line.strip())


def _iter_json_array(text: str) -> Iterator[tuple[int, Any, str]]:
    """Yield (start line, object, raw json) for each element of a top-level JSON array."""
    decoder = json.JSONDecoder()
    pos = text.index("[") + 1
    line, last = 1, 0
    while True:
        while pos < len(text) and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(text) or text[pos] == "]":
            return
        obj, end = decoder.raw_decode(text, pos)
        line += text.count("\n", last, pos)
        last = pos
        yield line, obj, " ".join(text[pos:end].split())
        pos = end


def _event_from_json(filename: str, number: int, obj: Any, raw: str) -> LogEvent:
    fields = _flatten(obj) if isinstance(obj, dict) else {}
    return _build_event(filename, number, fields, raw)


def _parse_json(filename: str, text: str) -> Iterator[LogEvent]:
    """Supports a top-level array of objects, or JSON Lines (one object per line)."""
    if text.lstrip().startswith("["):
        for number, obj, raw in _iter_json_array(text):
            yield _event_from_json(filename, number, obj, raw)
        return
    for number, line in _lines(text):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            obj = None  # keep the line (raw_text) even if it is not valid JSON
        yield _event_from_json(filename, number, obj, line.strip())


# ---------- public API ----------

def parse_file(path: str | Path, base_dir: str | Path | None = None) -> list[LogEvent]:
    path = Path(path)
    filename = path.relative_to(base_dir).as_posix() if base_dir else path.name
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return list(_parse_csv(filename, text))
    if suffix in {".json", ".jsonl", ".ndjson"}:
        return list(_parse_json(filename, text))
    return list(_parse_text_log(filename, text))


def iter_log_files(logs_dir: str | Path) -> list[Path]:
    root = Path(logs_dir)
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)


def parse_directory(logs_dir: str | Path) -> list[LogEvent]:
    events: list[LogEvent] = []
    for file in iter_log_files(logs_dir):
        events.extend(parse_file(file, base_dir=logs_dir))
    return events
