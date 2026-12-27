"""Read-only database engine layer for DuckDB and SQLite."""
from __future__ import annotations

import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal

import duckdb

from src.config import Settings, get_settings

Dialect = Literal["duckdb", "sqlite"]

SQLITE_SUFFIXES = frozenset({".sqlite", ".sqlite3", ".db"})
SQLITE_SYSTEM_TABLES = frozenset({
    "sqlite_master",
    "sqlite_schema",
    "sqlite_temp_master",
    "sqlite_temp_schema",
})
SQLITE_BLOCKED_FUNCTIONS = frozenset({
    "load_extension",
    "readfile",
    "writefile",
    "fts3_tokenizer",
    "edit",
    "sqlar_compress",
    "sqlar_uncompress",
})
_SQLITE_READONLY_PRAGMAS = frozenset({
    "table_info",
    "table_xinfo",
    "foreign_key_list",
    "index_list",
    "index_info",
})
_SQLITE_RECURSIVE = getattr(sqlite3, "SQLITE_RECURSIVE", 33)
_SQLITE_PROGRESS_INTERVAL = 10_000


def detect_dialect(path: Path | None = None, dialect: str | None = None) -> Dialect:
    if dialect is not None:
        normalized = dialect.lower()
        if normalized not in ("duckdb", "sqlite"):
            raise ValueError(f"Unsupported dialect: {dialect!r} (expected 'duckdb' or 'sqlite')")
        return normalized  # type: ignore[return-value]
    if path is None:
        path = get_settings().db_file
    return "sqlite" if Path(path).suffix.lower() in SQLITE_SUFFIXES else "duckdb"


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _duckdb_temp_dir() -> Path:
    """Single reusable dedicated spill folder inside the system temp directory.
    DuckDB still permits file access inside its temp_directory, so this folder
    holds nothing else and avoids writing `.tmp` into read-only DB directories."""
    tmp = Path(tempfile.gettempdir()) / "nl-to-sql-agent-duckdb-tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    return tmp


def connect_readonly(
    path: Path | None = None, settings: Settings | None = None
) -> duckdb.DuckDBPyConnection:
    s = settings or get_settings()
    resolved = Path(path or s.db_file).resolve()
    con = duckdb.connect(
        str(resolved),
        read_only=True,
        config={
            "enable_external_access": False,
            "autoload_known_extensions": False,
            "autoinstall_known_extensions": False,
            "allow_community_extensions": False,
            "memory_limit": s.db_memory_limit,
            "threads": s.db_threads,
            "temp_directory": str(_duckdb_temp_dir()),
            "max_temp_directory_size": s.db_max_temp_size,
        },
    )
    con.execute("SET lock_configuration = true")  # must be last
    return con


def _sqlite_authorizer(*, allow_system_tables: bool = False):
    def authorize(action: int, arg1: str | None, arg2: str | None, db: str | None, src: str | None) -> int:
        if action in (sqlite3.SQLITE_SELECT, _SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            if not allow_system_tables and (arg1 or "").lower() in SQLITE_SYSTEM_TABLES:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            if (arg2 or "").lower() in SQLITE_BLOCKED_FUNCTIONS:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if allow_system_tables and action == sqlite3.SQLITE_PRAGMA:
            if (arg1 or "").lower() in _SQLITE_READONLY_PRAGMAS:
                return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return authorize


def connect_sqlite_readonly(
    path: Path | None = None,
    settings: Settings | None = None,
    *,
    allow_system_tables: bool = False,
) -> sqlite3.Connection:
    s = settings or get_settings()
    resolved = Path(path or s.db_file).resolve()
    uri = resolved.as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    # Must be executed before attaching the authorizer, which denies PRAGMA.
    con.execute("PRAGMA query_only = ON")
    con.set_authorizer(_sqlite_authorizer(allow_system_tables=allow_system_tables))
    return con


def list_tables(con: duckdb.DuckDBPyConnection | sqlite3.Connection, dialect: Dialect = "duckdb") -> frozenset[str]:
    if dialect == "sqlite" or isinstance(con, sqlite3.Connection):
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    else:
        rows = con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall()
    return frozenset(r[0].lower() for r in rows)


def _run_duckdb_query(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    timeout_s: float,
    max_rows: int,
) -> tuple[list[str], list[tuple], bool]:
    timed_out = threading.Event()

    def interrupt() -> None:
        timed_out.set()
        con.interrupt()

    timer = threading.Timer(timeout_s, interrupt)
    timer.start()
    try:
        cur = con.execute(sql)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(max_rows + 1) if columns else []
    except duckdb.InterruptException as e:
        if timed_out.is_set():
            raise TimeoutError(f"Query exceeded {timeout_s}s") from e
        raise
    finally:
        timer.cancel()
        timer.join()
    return columns, rows[:max_rows], len(rows) > max_rows


def _run_sqlite_query(
    con: sqlite3.Connection,
    sql: str,
    timeout_s: float,
    max_rows: int,
) -> tuple[list[str], list[tuple], bool]:
    deadline = time.monotonic() + timeout_s
    timed_out = False

    def handler() -> int:
        nonlocal timed_out
        if time.monotonic() >= deadline:
            timed_out = True
            return 1
        return 0

    con.set_progress_handler(handler, _SQLITE_PROGRESS_INTERVAL)
    try:
        cur = con.execute(sql)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(max_rows + 1) if columns else []
    except sqlite3.OperationalError as e:
        if timed_out and "interrupted" in str(e).lower():
            raise TimeoutError(f"Query exceeded {timeout_s}s") from e
        raise
    finally:
        con.set_progress_handler(None, 0)
    return columns, rows[:max_rows], len(rows) > max_rows


def run_query(
    con: duckdb.DuckDBPyConnection | sqlite3.Connection,
    sql: str,
    timeout_s: float | None = None,
    max_rows: int | None = None,
) -> tuple[list[str], list[tuple], bool]:
    """Return (columns, rows, truncated). One query per connection at a time.

    DuckDB timeouts use con.interrupt() (best-effort at engine checkpoints).
    SQLite timeouts use set_progress_handler() (checked periodically by the VM)."""
    s = get_settings()
    timeout_s = s.query_timeout_s if timeout_s is None else timeout_s
    max_rows = s.max_rows if max_rows is None else max_rows
    if isinstance(con, sqlite3.Connection):
        return _run_sqlite_query(con, sql, timeout_s, max_rows)
    return _run_duckdb_query(con, sql, timeout_s, max_rows)


def execute_readonly(
    sql: str,
    db_path: Path | None = None,
    timeout_s: float | None = None,
    max_rows: int | None = None,
    dialect: str | None = None,
) -> tuple[list[str], list[tuple], bool]:
    resolved_dialect = detect_dialect(db_path, dialect)
    con = connect_sqlite_readonly(db_path) if resolved_dialect == "sqlite" else connect_readonly(db_path)
    try:
        return run_query(con, sql, timeout_s=timeout_s, max_rows=max_rows)
    finally:
        con.close()


def _is_text_type(col_type: str, dialect: Dialect) -> bool:
    t = (col_type or "").upper()
    if dialect == "sqlite" and not t:
        return True
    return any(tok in t for tok in ("CHAR", "TEXT", "CLOB", "STRING", "VARCHAR"))


def _sample_column_values(
    con: duckdb.DuckDBPyConnection | sqlite3.Connection,
    table: str,
    column: str,
    limit: int,
) -> list[str]:
    qt, qc = quote_ident(table), quote_ident(column)
    sql = f"SELECT DISTINCT {qc} FROM {qt} WHERE {qc} IS NOT NULL LIMIT {int(limit)}"
    try:
        _, rows, _ = run_query(con, sql, timeout_s=2.0, max_rows=limit)
    except Exception:
        return []
    out: list[str] = []
    for (v,) in rows:
        if isinstance(v, str) and len(v) <= 80:
            out.append(v)
    return out


def _inspect_duckdb(
    db_path: Path | None, sample_values: bool, sample_limit: int
) -> dict:
    con = connect_readonly(db_path)
    try:
        col_rows = con.execute(
            """SELECT table_name, column_name, data_type
               FROM information_schema.columns
               WHERE table_schema = 'main'
               ORDER BY table_name, ordinal_position"""
        ).fetchall()
        tables_map: dict[str, dict] = {}
        for tname, cname, dtype in col_rows:
            entry = tables_map.setdefault(
                tname, {"name": tname, "columns": [], "primary_key": [], "foreign_keys": []}
            )
            entry["columns"].append({"name": cname, "type": dtype, "pk": False})

        try:
            constraints = con.execute(
                """SELECT table_name, constraint_type, constraint_column_names, constraint_text
                   FROM duckdb_constraints()
                   WHERE schema_name = 'main'"""
            ).fetchall()
            for tname, ctype, ccols, ctext in constraints:
                if tname not in tables_map:
                    continue
                if ctype == "PRIMARY KEY" and ccols:
                    tables_map[tname]["primary_key"] = list(ccols)
                    pk_set = set(ccols)
                    for col in tables_map[tname]["columns"]:
                        if col["name"] in pk_set:
                            col["pk"] = True
                elif ctype == "FOREIGN KEY" and ctext:
                    tables_map[tname]["foreign_keys"].append({"definition": str(ctext)})
        except Exception:
            pass

        if sample_values:
            for entry in tables_map.values():
                for col in entry["columns"]:
                    if _is_text_type(col["type"], "duckdb"):
                        samples = _sample_column_values(con, entry["name"], col["name"], sample_limit)
                        if samples:
                            col["samples"] = samples
    finally:
        con.close()
    return {"dialect": "duckdb", "tables": list(tables_map.values())}


def _inspect_sqlite(
    db_path: Path | None, sample_values: bool, sample_limit: int
) -> dict:
    con = connect_sqlite_readonly(db_path, allow_system_tables=True)
    try:
        table_names = [
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        tables: list[dict] = []
        for tname in table_names:
            qt = quote_ident(tname)
            info_rows = con.execute(f"PRAGMA table_info({qt})").fetchall()
            columns = []
            pk_cols: list[tuple[int, str]] = []
            for _, cname, ctype, _, _, pk_pos in info_rows:
                is_pk = bool(pk_pos)
                if is_pk:
                    pk_cols.append((pk_pos, cname))
                col_entry: dict = {"name": cname, "type": ctype or "ANY", "pk": is_pk}
                if sample_values and _is_text_type(ctype, "sqlite"):
                    samples = _sample_column_values(con, tname, cname, sample_limit)
                    if samples:
                        col_entry["samples"] = samples
                columns.append(col_entry)
            pk_cols.sort()

            fks = []
            for fk_row in con.execute(f"PRAGMA foreign_key_list({qt})").fetchall():
                # (id, seq, table, from, to, on_update, on_delete, match)
                fks.append({"from": fk_row[3], "table": fk_row[2], "to": fk_row[4]})

            tables.append({
                "name": tname,
                "columns": columns,
                "primary_key": [c for _, c in pk_cols],
                "foreign_keys": fks,
            })
    finally:
        con.close()
    return {"dialect": "sqlite", "tables": tables}


def inspect_schema(
    db_path: Path | None = None,
    dialect: str | None = None,
    sample_values: bool = False,
    sample_limit: int = 3,
) -> dict:
    resolved_dialect = detect_dialect(db_path, dialect)
    if resolved_dialect == "sqlite":
        return _inspect_sqlite(db_path, sample_values, sample_limit)
    return _inspect_duckdb(db_path, sample_values, sample_limit)


def format_schema(info: dict) -> str:
    lines: list[str] = []
    for table in info["tables"]:
        col_parts = []
        for col in table["columns"]:
            part = f"{col['name']} {col['type']}"
            if col.get("samples"):
                vals = ", ".join(repr(s) for s in col["samples"])
                part += f" [e.g. {vals}]"
            col_parts.append(part)
        line = f"{table['name']}({', '.join(col_parts)})"
        extras: list[str] = []
        if table.get("primary_key"):
            extras.append("PK: " + ", ".join(table["primary_key"]))
        fk_parts = []
        for fk in table.get("foreign_keys", []):
            if "definition" in fk:
                fk_parts.append(fk["definition"])
            else:
                fk_parts.append(f"{fk['from']} -> {fk['table']}.{fk['to']}")
        if fk_parts:
            extras.append("FK: " + "; ".join(fk_parts))
        if extras:
            line += "  -- " + " | ".join(extras)
        lines.append(line)
    return "\n".join(lines)
