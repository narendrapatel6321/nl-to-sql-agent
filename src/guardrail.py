"""Deterministic SQL guardrail. It runs before the database sees a query.
The engine lockdown in src/db.py (DuckDB config / SQLite authorizer) is the second, independent layer."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from src.db import (
    SQLITE_BLOCKED_FUNCTIONS,
    Dialect,
    connect_sqlite_readonly,
    detect_dialect,
    execute_readonly,
)

BLOCKED_FUNCTIONS = frozenset({
    "glob",
    "query",
    "query_table",
    "getenv",
    "getvariable",
    "current_setting",
    "sleep_ms",
    "which_secret",
    "sqlite_scan",
    "postgres_scan",
    "mysql_scan",
    "http_get",
    "json_read",
})
BLOCKED_PREFIXES = ("read_", "parquet_", "iceberg_", "delta_")
FORBIDDEN_NODES = tuple(
    getattr(exp, name)
    for name in (
        "Insert", "Update", "Delete", "Merge", "Drop", "Create", "Alter", "Attach",
        "Detach", "Copy", "Command", "Set", "Pragma", "Use", "TruncateTable", "Into",
        "LoadData", "Install", "Export", "Grant",
    )
    if hasattr(exp, name)
)


class GuardrailError(ValueError):
    def __init__(self, message: str, repairable: bool = False):
        super().__init__(message)
        self.repairable = repairable  # True for syntax mistakes, never for policy


def _check_engine_agreement(sql: str, dialect: Dialect, db_path: Path | None) -> None:
    """Confirm the target engine's own parser reads `sql` as a single SELECT."""
    if dialect == "duckdb":
        try:
            own = duckdb.extract_statements(sql)
        except duckdb.Error as e:
            raise GuardrailError(f"SQL did not parse: {e}", repairable=True) from e
        if len(own) != 1 or own[0].type != duckdb.StatementType.SELECT:
            raise GuardrailError("DuckDB does not read this as a single SELECT")
        return

    # SQLite: verify single complete statement and validate with EXPLAIN on a
    # read-only authorizer-locked connection (no rows are executed).
    stripped = sql.strip()
    candidate = stripped if stripped.endswith(";") else stripped + ";"
    if not sqlite3.complete_statement(candidate):
        raise GuardrailError("SQL did not parse as a complete SQLite statement", repairable=True)
    if db_path is not None:
        con = connect_sqlite_readonly(db_path)
        try:
            con.execute(f"EXPLAIN {stripped}").fetchall()
        except sqlite3.ProgrammingError as e:
            msg = str(e)
            if "one statement" in msg.lower():
                raise GuardrailError(f"Exactly one statement is allowed: {msg}") from e
            raise GuardrailError(f"SQL did not parse: {msg}", repairable=True) from e
        except sqlite3.DatabaseError as e:
            msg = str(e)
            if "not authorized" in msg.lower():
                raise GuardrailError(f"SQLite policy blocked query: {msg}") from e
            raise GuardrailError(f"SQL did not parse: {msg}", repairable=True) from e
        finally:
            con.close()


def validate(
    sql: str,
    allowed_tables: frozenset[str],
    dialect: Dialect = "duckdb",
    db_path: Path | None = None,
) -> exp.Expression:
    """Return the parsed query, or raise GuardrailError."""
    if not sql or not sql.strip():
        raise GuardrailError("SQL is empty", repairable=True)
    resolved_dialect = detect_dialect(db_path, dialect)
    blocked_fns = SQLITE_BLOCKED_FUNCTIONS if resolved_dialect == "sqlite" else BLOCKED_FUNCTIONS
    blocked_prefixes = () if resolved_dialect == "sqlite" else BLOCKED_PREFIXES

    try:
        parsed = sqlglot.parse(sql, read=resolved_dialect)
    except (SqlglotError, RecursionError) as e:
        raise GuardrailError(f"SQL did not parse: {e}", repairable=True) from e
    statements = [s for s in parsed if s is not None and not isinstance(s, exp.Semicolon)]
    if len(statements) != 1:
        raise GuardrailError(f"Exactly one statement is allowed, got {len(statements)}")

    tree = statements[0]
    root = tree
    while isinstance(root, exp.Subquery):
        root = root.this
    if not isinstance(root, (exp.Select, exp.SetOperation)):
        raise GuardrailError(f"Only SELECT / WITH queries are allowed, got {type(root).__name__}")

    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise GuardrailError(f"Forbidden operation: {type(node).__name__}")
        if isinstance(node, exp.Func):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name in blocked_fns or (blocked_prefixes and name.startswith(blocked_prefixes)):
                raise GuardrailError(f"Forbidden function: {name}")
        if isinstance(node, exp.Table):
            if resolved_dialect == "duckdb" and isinstance(node.this, exp.GenerateSeries):
                continue
            name = node.name.lower()
            if (
                not isinstance(node.this, exp.Identifier)
                or node.catalog
                or node.db.lower() not in ("", "main")
                or name not in allowed_tables | ctes
            ):
                raise GuardrailError(
                    f"Table or table function not allowed: {node.sql(resolved_dialect)}"
                )

    _check_engine_agreement(sql, resolved_dialect, db_path)
    return tree


def execute_validated(
    sql: str,
    db_path: Path | None = None,
    timeout_s: float | None = None,
    max_rows: int | None = None,
    dialect: str | None = None,
) -> tuple[list[str], list[tuple], bool]:
    """Run SQL that has passed validate() on a fresh locked-down connection.
    Rows are capped with fetchmany; the SQL is never rewritten with LIMIT."""
    return execute_readonly(sql, db_path=db_path, timeout_s=timeout_s, max_rows=max_rows, dialect=dialect)


def safe_execute(
    sql: str,
    allowed_tables: frozenset[str],
    db_path: Path | None = None,
    dialect: str | None = None,
    **limits,
):
    resolved_dialect = detect_dialect(db_path, dialect)
    validate(sql, allowed_tables, dialect=resolved_dialect, db_path=db_path)
    return execute_validated(sql, db_path=db_path, dialect=resolved_dialect, **limits)
