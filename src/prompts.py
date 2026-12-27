"""Prompt building shared by the baseline runner and the graph, so that the
graph's `baseline` and `semantic` variants send the same text as B0 and B1."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import yaml

from src.db import format_schema, quote_ident

DIALECT_LABELS = {"duckdb": "DuckDB", "sqlite": "SQLite"}


def schema_text(con, dialect: str = "duckdb") -> str:
    if dialect == "sqlite" or isinstance(con, sqlite3.Connection):
        table_names = [
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        tables = []
        for tname in table_names:
            cols = [
                {"name": c[1], "type": c[2] or "ANY", "pk": bool(c[5])}
                for c in con.execute(f"PRAGMA table_info({quote_ident(tname)})").fetchall()
            ]
            fks = [
                {"from": fk[3], "table": fk[2], "to": fk[4]}
                for fk in con.execute(f"PRAGMA foreign_key_list({quote_ident(tname)})").fetchall()
            ]
            tables.append({"name": tname, "columns": cols, "primary_key": [], "foreign_keys": fks})
        return format_schema({"dialect": "sqlite", "tables": tables})
    rows = con.execute(
        """SELECT table_name, string_agg(column_name || ' ' || data_type, ', ' ORDER BY ordinal_position)
           FROM information_schema.columns
           WHERE table_schema = 'main'
           GROUP BY 1 ORDER BY 1"""
    ).fetchall()
    return "\n".join(f"{t}({cols})" for t, cols in rows)


def build_context(
    schema: str,
    context: str,
    semantic_path: Path | None = None,
    evidence: str | None = None,
) -> str:
    parts = [f"Schema:\n{schema}"]
    if context == "semantic" and semantic_path and semantic_path.exists():
        raw = semantic_path.read_text(encoding="utf-8")
        as_of = (yaml.safe_load(raw) or {}).get("as_of_date")
        if as_of:
            parts.insert(0, f"The data is complete through {as_of}; treat that date as today.")
        parts.append(f"Business definitions:\n{raw}")
    if evidence and evidence.strip():
        parts.append(f"Hint:\n{evidence.strip()}")
    return "\n\n".join(parts)


def system_prompt(
    schema: str,
    context: str,
    semantic_path: Path | None = None,
    dialect: str = "duckdb",
    evidence: str | None = None,
) -> str:
    label = DIALECT_LABELS.get(dialect.lower(), dialect)
    header = (
        f"You write one {label} SELECT query that answers the question. "
        "Reply with SQL only. Select exactly the columns the question asks for."
    )
    return f"{header}\n\n{build_context(schema, context, semantic_path, evidence=evidence)}"


def extract_sql(text: str) -> str:
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (fence.group(1) if fence else text).strip()
