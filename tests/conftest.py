"""Shared pytest setup: put src/ on the path (same as the app) and provide fixtures."""
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def enterprise_db(tmp_path):
    """A tiny stand-in for data/mwi_dataset/database/mwi_enterprise.db."""
    path = tmp_path / "mwi_enterprise.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE employees (emp_id TEXT PRIMARY KEY, name TEXT, department TEXT);
        CREATE TABLE creators  (creator_id TEXT PRIMARY KEY, name TEXT, tier TEXT);
        CREATE TABLE payouts (
            payout_id   TEXT PRIMARY KEY,
            creator_id  TEXT REFERENCES creators(creator_id),
            net_inr     REAL,
            status      TEXT,
            approved_by TEXT REFERENCES employees(emp_id)
        );
        CREATE TABLE audit_notes (note TEXT);

        INSERT INTO employees VALUES
            ('EMP-007', 'Asha Verma', 'Finance'),
            ('EMP-027', 'Ravi Menon', 'Treasury'),
            ('EMP-031', 'Meera Iyer', 'Finance');
        INSERT INTO creators VALUES
            ('CRT-001', 'Kabir Shah', 'Partner'),
            ('CRT-002', 'Nisha Rao', 'Standard');
        INSERT INTO payouts VALUES
            ('PAY-0001', 'CRT-001', 125000.0, 'APPROVED', 'EMP-031'),
            ('PAY-0002', 'CRT-002', 8400.5,   'PENDING',  NULL),
            ('PAY-0003', 'CRT-001', 560000.0, 'APPROVED', 'EMP-031');
        INSERT INTO audit_notes VALUES ('flagged for review'), ('duplicate invoice');
        """
    )
    conn.commit()
    conn.close()
    return path


class FakeLLM:
    """Returns scripted replies in order and records every prompt it receives."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.replies.pop(0)


@pytest.fixture
def fake_llm():
    return FakeLLM


@pytest.fixture
def logs_dir(tmp_path):
    """Sample logs in all three formats."""
    root = tmp_path / "logs"
    root.mkdir()
    (root / "auth.log").write_text(
        "2026-11-17 09:15:02 WARN auth Failed login for EMP-027 from 10.1.2.3\n"
        "2026-11-17 09:16:40 INFO auth Login success for EMP-027 from 10.1.2.3\n"
        "2026-11-18 08:00:00 WARN auth Failed login for EMP-027 from 10.1.2.3\n"
        "2026-11-17 11:00:00 WARN auth Failed login for EMP-012 from 10.9.9.9\n",
        encoding="utf-8",
    )
    (root / "events.csv").write_text(
        "timestamp,user_id,source_ip,event,details\n"
        "2026-11-17 10:00:00,EMP-027,172.16.0.4,LOGIN_FAILED,bad password\n"
        "2026-11-17 10:05:00,EMP-031,172.16.0.5,PAYOUT_APPROVED,PAY-0003\n",
        encoding="utf-8",
    )
    (root / "audit.json").write_text(
        '[\n  {"ts": "2026-11-17T12:30:00", "emp_id": "EMP-027", "action": "export_report"}\n]\n',
        encoding="utf-8",
    )
    return root
