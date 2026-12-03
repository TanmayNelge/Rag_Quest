"""Schema introspection for the Phase 1 database tool.

Collects tables, columns, primary keys, foreign keys and a few sample rows so the LLM
can write correct SQL and we know which column identifies a row (for [SQL: table:PK]).
"""

import json
import os
from dataclasses import dataclass, field
from typing import Any

from tools.sql_guard import connect_readonly

SAMPLE_ROWS = int(os.getenv("SCHEMA_SAMPLE_ROWS", "3"))


def _q(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


@dataclass
class ColumnInfo:
    name: str
    type: str
    pk_order: int          # 0 = not part of the PK, 1..n = position in the PK
    notnull: bool


@dataclass
class TableInfo:
    name: str
    kind: str              # "table" | "view"
    columns: list[ColumnInfo]
    foreign_keys: list[tuple[str, str, str]] = field(default_factory=list)  # (col, ref_table, ref_col)
    sample_rows: list[dict[str, Any]] = field(default_factory=list)

    @property
    def pk_columns(self) -> list[str]:
        return [c.name for c in sorted(self.columns, key=lambda c: c.pk_order) if c.pk_order]

    @property
    def citation_keys(self) -> list[str]:
        """Columns that identify a row for citations: the PK, else rowid for plain tables."""
        if self.pk_columns:
            return self.pk_columns
        return ["rowid"] if self.kind == "table" else []


@dataclass
class SchemaInfo:
    tables: dict[str, TableInfo]

    def to_prompt(self) -> str:
        blocks = []
        for t in self.tables.values():
            keys = ", ".join(t.citation_keys) or "none"
            lines = [f"TABLE {t.name} (row key for citations: {keys})"]
            for c in t.columns:
                lines.append(f"  - {c.name} {c.type or 'ANY'}{' PK' if c.pk_order else ''}")
            for col, ref_table, ref_col in t.foreign_keys:
                lines.append(f"  FK: {col} -> {ref_table}.{ref_col}")
            if t.sample_rows:
                lines.append("  sample rows:")
                for row in t.sample_rows:
                    lines.append("    " + json.dumps(row, default=str)[:300])
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)


def introspect(db_path, sample_rows: int | None = None) -> SchemaInfo:
    n_samples = SAMPLE_ROWS if sample_rows is None else sample_rows
    conn = connect_readonly(db_path)
    try:
        objects = conn.execute(
            "SELECT name, type FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        tables: dict[str, TableInfo] = {}
        for name, kind in ((o["name"], o["type"]) for o in objects):
            cols = [ColumnInfo(r["name"], r["type"], r["pk"], bool(r["notnull"]))
                    for r in conn.execute(f"PRAGMA table_info({_q(name)})")]
            fks = [(r["from"], r["table"], r["to"])
                   for r in conn.execute(f"PRAGMA foreign_key_list({_q(name)})")]
            samples = [dict(r) for r in conn.execute(f"SELECT * FROM {_q(name)} LIMIT {int(n_samples)}")]
            tables[name] = TableInfo(name, kind, cols, fks, samples)
        return SchemaInfo(tables)
    finally:
        conn.close()
