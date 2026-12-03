"""
Phase 1 - Database tool for the MWI RAG agent.

Answers questions about structured enterprise data (payouts, employees, creators ...)
by writing SQL with the LLM, running it READ-ONLY, and returning the real rows WITH
citations:
    [SQL: payouts:PAY-0001]    (one row, identified by table + primary key)
    [SQL: payouts:*]           (table-level: aggregates, or the key columns were not returned)

How it works:
    schema + sample rows -> LLM writes SQL -> guarded read-only run (single SELECT, row cap,
    timeout) -> on error the SQL + error go back to the LLM for a retry -> rows become citations.

Usage:
    python src/tools/database.py "Who approved payout PAY-0001?"
    python src/tools/database.py "How many payouts are pending?" --json

Import from the agent:
    from tools.database import query_database
    out = query_database("Who approved payout PAY-0001?")
    # -> {"results": ["payouts.payout_id=PAY-0001, approved_by=EMP-031", ...],
    #     "citations": ["[SQL: payouts:PAY-0001]", ...],
    #     ...extras: sql, rows, row_citations, columns, truncated, attempts, error}
"""

import json
import os
import re
import sqlite3
import sys
from pathlib import Path

# Make `config` and the sibling `tools.*` modules importable.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DB_PATH                                    # noqa: E402
from tools._llm import LLMError, call_llm, get_default_llm    # noqa: E402
from tools.db_schema import SchemaInfo, introspect            # noqa: E402
from tools.sql_guard import QueryOutcome, SQLGuardError, run_readonly  # noqa: E402

MAX_RETRIES = int(os.getenv("SQL_MAX_RETRIES", "2"))

SYSTEM_PROMPT = """You are a careful SQLite expert. Convert the user's question into ONE read-only SQLite query.

Rules:
- Output ONLY the SQL. No explanations, no markdown fences.
- Use only the tables and columns in the schema.
- For every table whose rows you return, also select that table's row key (shown in the
  schema as "row key for citations"), aliased as <table>__<column>.
  Example: SELECT p.payout_id AS payouts__payout_id, p.net_inr, e.name
  This is required for citations. For pure aggregates (COUNT/SUM/AVG/GROUP BY) it is not.
- Use exact IDs from the question (e.g. 'PAY-0001'); use LIKE only for fuzzy text.
- Join through foreign keys when the answer needs another table (e.g. approver names).
- Never write INSERT/UPDATE/DELETE/DDL/PRAGMA."""

_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.S | re.I)


# --------------------------------------------------------------------------
# 1. PROMPT + SQL EXTRACTION
# --------------------------------------------------------------------------

def extract_sql(text: str) -> str:
    match = _FENCE_RE.search(text or "")
    return (match.group(1) if match else (text or "")).strip()


def _build_prompt(schema: SchemaInfo, question: str, prev_sql, prev_error) -> str:
    parts = [f"SCHEMA:\n{schema.to_prompt()}", f"QUESTION: {question}"]
    if prev_sql and prev_error:
        parts.append(f"Your previous SQL failed.\nSQL: {prev_sql}\nERROR: {prev_error}\n"
                     "Return a corrected query.")
    return "\n\n".join(parts)


# --------------------------------------------------------------------------
# 2. CITATIONS
# --------------------------------------------------------------------------

def build_citations(schema: SchemaInfo, outcome: QueryOutcome):
    """Return (row_citations, table_citations).

    row_citations[i] lists the [SQL: table:PK] tags behind row i - only for tables whose key
    columns the model returned (as <table>__<column>). Any table that was read but has no
    row-level citation falls back to a table-level [SQL: table:*].
    """
    columns = {c.lower(): c for c in outcome.columns}
    position = {c: n for n, c in enumerate(outcome.columns)}
    row_citations: list[list[str]] = [[] for _ in outcome.rows]
    row_level_tables: set[str] = set()

    matches = []                                   # (table, key-column aliases) that were returned
    for table in schema.tables.values():
        keys = table.citation_keys
        aliases = [columns.get(f"{table.name}__{k}".lower()) for k in keys]
        if keys and all(aliases):
            matches.append((table, aliases))
    # cite tables in the order the model selected their key columns (main table first)
    matches.sort(key=lambda m: position[m[1][0]])

    for table, aliases in matches:
        for i, row in enumerate(outcome.rows):
            values = [row[a] for a in aliases]
            if any(v is None for v in values):      # e.g. LEFT JOIN with no match
                continue
            row_citations[i].append(f"[SQL: {table.name}:{'|'.join(str(v) for v in values)}]")
            row_level_tables.add(table.name)

    table_citations = [f"[SQL: {name}:*]" for name in sorted(outcome.tables_read - row_level_tables)]
    return row_citations, table_citations


def _row_text(row: dict) -> str:
    """'payouts__payout_id' is shown as 'payouts.payout_id' so the synthesizer reads it naturally."""
    return ", ".join(f"{k.replace('__', '.', 1) if '__' in k else k}={v}" for k, v in row.items())


def _dedupe(items):
    return list(dict.fromkeys(items))


# --------------------------------------------------------------------------
# 3. PUBLIC API  -  the shape the whole team agreed on
# --------------------------------------------------------------------------

def _failure(error: str, attempts=None, sql=None) -> dict:
    return {"results": [], "citations": [], "sql": sql, "rows": [], "row_citations": [],
            "columns": [], "truncated": False, "attempts": attempts or [], "error": error}


def query_database(question: str, llm=None, db_path=None, max_retries=None, row_limit=None) -> dict:
    """Return {"results": [row text...], "citations": ["[SQL: ...]", ...], ...extras}.

    Never raises for expected problems (bad SQL, missing key, missing DB): check `error`.
    `llm` can be any object with .complete(system, prompt) or a function (system, prompt).
    """
    db_path = Path(db_path) if db_path else Path(DB_PATH)
    max_retries = MAX_RETRIES if max_retries is None else max_retries

    try:
        schema = introspect(db_path)
        llm = llm or get_default_llm()
    except (FileNotFoundError, LLMError) as exc:
        return _failure(str(exc))

    attempts: list[dict] = []
    prev_sql = prev_error = None

    for _ in range(max_retries + 1):
        try:
            raw = call_llm(llm, SYSTEM_PROMPT, _build_prompt(schema, question, prev_sql, prev_error))
        except LLMError as exc:
            return _failure(str(exc), attempts)
        sql = extract_sql(raw)
        try:
            outcome = run_readonly(db_path, sql, row_limit=row_limit)
        except (SQLGuardError, sqlite3.Error) as exc:
            attempts.append({"sql": sql, "error": str(exc)})
            prev_sql, prev_error = sql, str(exc)
            continue

        attempts.append({"sql": sql, "error": None})
        row_citations, table_citations = build_citations(schema, outcome)
        return {
            "results": [_row_text(r) for r in outcome.rows],
            "citations": _dedupe([c for cites in row_citations for c in cites] + table_citations),
            "sql": outcome.sql,
            "rows": outcome.rows,
            "row_citations": row_citations,
            "columns": outcome.columns,
            "truncated": outcome.truncated,
            "attempts": attempts,
            "error": None,
        }

    return _failure(f"Could not produce a working query after {len(attempts)} attempts: {prev_error}",
                    attempts, prev_sql)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    question = " ".join(args) or "Who approved payout PAY-0001?"
    out = query_database(question)

    if "--json" in sys.argv:
        print(json.dumps(out, indent=2, default=str))
    elif out["error"]:
        print(f"Question: {question}\nERROR: {out['error']}")
    else:
        print(f"Question: {question}\nSQL: {out['sql']}\n")
        for text, cites in zip(out["results"], out["row_citations"]):
            print(f"  {text}  {' '.join(cites)}")
        print("\nCitations:", " ".join(out["citations"]) or "(none)")
        if out["truncated"]:
            print("(truncated to the row limit)")
