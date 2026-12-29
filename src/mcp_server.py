"""Thin MCP stdio wrapper around the agent and deterministic read-only SQL tools.

  uv run mcp dev src/mcp_server.py
  uv run python src/mcp_server.py --db path/to/db.sqlite --semantic path/to/sem.yaml --dialect sqlite
  uv run python src/mcp_server.py --db path/to/db.sqlite --no-llm --export-root /tmp/exports
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import decimal
import errno
import math
import os
import stat
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work


@contextlib.contextmanager
def redirect_prints_to_stderr():
    """Redirect accidental stdout writes to stderr to protect MCP stdio JSON-RPC framing."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


with redirect_prints_to_stderr():
    import yaml
    from mcp.server import MCPServer

    from src.config import LazyLLMClient, LLMClient, Settings, env_disables_llm, load_settings
    from src.db import (
        ExportError,
        connect_readonly,
        connect_sqlite_readonly,
        detect_dialect,
        export_sql_to_parquet_file,
        format_schema,
        inspect_schema,
        list_tables,
        sanitize_sample_value,
    )
    from src.graph import ask, build_graph, unified_payload
    from src.guardrail import GuardrailError, classify_guardrail_error, execute_validated, validate
    from src.nodes import VARIANTS

MAX_QUESTION_CHARS = 2000
MAX_SEMANTIC_YAML_BYTES = 262_144
MAX_SCHEMA_TABLES = 200
MAX_SCHEMA_CHARS = 32_768
MAX_SAMPLES_PER_COL = 3
MAX_SAMPLE_CHARS = 80
DEFAULT_EXPORT_MAX_ROWS = 500_000
DEFAULT_EXPORT_MAX_BYTES = 104_857_600
DEFAULT_EXPORT_MAX_UNCOMPRESSED_BYTES = 536_870_912
DEFAULT_EXPORT_TIMEOUT_S = 60.0


def safe_load_semantic_yaml(path: Path, max_bytes: int = MAX_SEMANTIC_YAML_BYTES) -> dict | None:
    """Safely load a semantic-layer YAML file without following symlinks or blocking on FIFOs."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as e:
        if e.errno == errno.ENOENT:
            return None
        if e.errno == errno.ELOOP:
            raise ValueError(f"Semantic YAML must not be a symlink: {path.name}") from e
        raise ValueError(f"Cannot open semantic YAML: {e}") from e

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("Semantic YAML must be a regular file")
        if st.st_size > max_bytes:
            raise ValueError(f"Semantic YAML exceeds {max_bytes} bytes")
        chunks: list[bytes] = []
        total = 0
        with os.fdopen(fd, "rb", closefd=False) as f:
            while True:
                chunk = f.read(min(65_536, max_bytes + 1 - total))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Semantic YAML exceeds {max_bytes} bytes")
                chunks.append(chunk)
        raw = b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"Semantic YAML is not valid UTF-8: {e}") from e
    finally:
        os.close(fd)

    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid semantic YAML: {e}") from e
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("Semantic YAML root must be a mapping")
    return data


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, decimal.Decimal):
        f = float(value)
        return f if math.isfinite(f) else str(value)
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    return str(value)


def _allowed_tables_for(db_path: Path, dialect: str, settings: Settings) -> frozenset[str]:
    con = (
        connect_sqlite_readonly(db_path, settings=settings, allow_system_tables=True)
        if dialect == "sqlite"
        else connect_readonly(db_path, settings=settings)
    )
    try:
        return list_tables(con, dialect)  # type: ignore[arg-type]
    finally:
        con.close()


def _truncate_schema_info(info: dict, *, include_samples: bool) -> tuple[list[str], dict[str, list[str]], bool]:
    tables_meta = info.get("tables", [])
    truncated = False
    kept_tables = tables_meta
    if len(tables_meta) > MAX_SCHEMA_TABLES:
        kept_tables = tables_meta[:MAX_SCHEMA_TABLES]
        truncated = True

    lines: list[str] = []
    col_samples: dict[str, list[str]] = {}
    used_chars = 0

    for table in kept_tables:
        sanitized_table = dict(table)
        sanitized_cols: list[dict[str, Any]] = []
        for col in table.get("columns", []):
            scol = dict(col)
            if include_samples and scol.get("samples"):
                cleaned = [
                    s
                    for v in scol["samples"][:MAX_SAMPLES_PER_COL]
                    if isinstance(v, str)
                    and (s := sanitize_sample_value(v, max_chars=MAX_SAMPLE_CHARS))
                ]
                if cleaned:
                    scol["samples"] = cleaned
                    col_samples[f"{table['name']}.{col['name']}"] = cleaned
                else:
                    scol.pop("samples", None)
            else:
                scol.pop("samples", None)
            sanitized_cols.append(scol)
        sanitized_table["columns"] = sanitized_cols

        formatted = format_schema({"tables": [sanitized_table]})
        projected = used_chars + len(formatted) + (1 if lines else 0)
        if lines and projected > MAX_SCHEMA_CHARS:
            truncated = True
            for col in table.get("columns", []):
                col_samples.pop(f"{table['name']}.{col['name']}", None)
            break
        lines.append(formatted)
        used_chars = projected

    return lines, col_samples, truncated


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run the nl-to-sql-agent MCP stdio server.")
    ap.add_argument("--db", type=Path, default=None, help="Database path (defaults to DB_PATH env var).")
    ap.add_argument("--semantic", type=Path, default=None, help="Optional semantic layer YAML (defaults to SEMANTIC_PATH env var).")
    ap.add_argument("--dialect", choices=["duckdb", "sqlite"], default=None, help="Database dialect (defaults to DIALECT env var or file suffix).")
    ap.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM client, .env loading, and query_sql_agent tool (or set MCP_DISABLE_LLM=true).",
    )
    ap.add_argument(
        "--export-root",
        type=Path,
        default=None,
        help="Directory for bounded Parquet exports (defaults to EXPORT_ROOT env var).",
    )
    return ap.parse_args(argv)


def build_server(
    llm: LLMClient | None = None,
    db_path: Path | None = None,
    semantic_path: Path | None = None,
    dialect: str | None = None,
    *,
    disable_llm: bool | None = None,
    export_root: Path | None = None,
) -> MCPServer:
    resolved_disable_llm = env_disables_llm() if disable_llm is None else bool(disable_llm)
    s = load_settings(load_env_file=not resolved_disable_llm)
    if s.mcp_disable_llm:
        resolved_disable_llm = True

    resolved_db = db_path if db_path is not None else s.db_file
    resolved_semantic = semantic_path if semantic_path is not None else s.semantic_file
    resolved_dialect = detect_dialect(resolved_db, dialect or s.dialect)
    resolved_export_root = export_root if export_root is not None else s.export_root

    if resolved_disable_llm:
        instructions = (
            f"Read-only analytics over the configured {resolved_dialect} database "
            "(zero-LLM mode). Call inspect_database_schema first, then run_sql for bounded "
            "queries or export_sql_to_parquet to materialize larger results as Parquet."
        )
    else:
        instructions = (
            f"Read-only analytics over the configured {resolved_dialect} database. Call "
            "inspect_database_schema first. query_sql_agent never blocks: if the question is "
            "ambiguous it returns status 'clarification_required' with choices, and you ask "
            "again with a more precise question. run_sql and export_sql_to_parquet execute "
            "validated read-only SQL directly."
        )

    server = MCPServer("nl-to-sql-agent", instructions=instructions)
    server._nl2sql_settings = s  # type: ignore[attr-defined]

    @server.tool()
    def inspect_database_schema(samples: bool = False) -> dict:
        """Compact table schema plus optional bounded sample values and business definitions."""
        with redirect_prints_to_stderr():
            info = inspect_schema(
                resolved_db,
                dialect=resolved_dialect,
                sample_values=bool(samples),
                sample_limit=MAX_SAMPLES_PER_COL,
                settings=s,
            )
            tables, col_samples, schema_truncated = _truncate_schema_info(
                info,
                include_samples=bool(samples),
            )
            semantic_layer: dict | None = None
            semantic_error: str | None = None
            if resolved_semantic is not None:
                try:
                    semantic_layer = safe_load_semantic_yaml(resolved_semantic)
                except ValueError as e:
                    semantic_error = str(e)
            payload: dict[str, Any] = {
                "dialect": resolved_dialect,
                "tables": tables,
                "semantic_layer": semantic_layer,
                "schema_truncated": schema_truncated,
            }
            if samples:
                payload["column_samples"] = col_samples
            if semantic_error is not None:
                payload["semantic_error"] = semantic_error
            return payload

    @server.tool()
    def run_sql(sql: str, max_rows: int = 500, timeout_s: float = 15.0) -> dict:
        """Validate and execute a single read-only SELECT/WITH query with row and time bounds."""
        with redirect_prints_to_stderr():
            if not isinstance(sql, str) or not sql.strip():
                return unified_payload(
                    status="failed",
                    dialect=resolved_dialect,
                    sql=sql if isinstance(sql, str) else None,
                    error="SQL is empty",
                    error_type="SYNTAX_ERROR",
                )
            bounded_rows = max(1, min(int(max_rows), s.max_rows))
            bounded_timeout = max(0.1, min(float(timeout_s), s.query_timeout_s))
            try:
                allowed = _allowed_tables_for(resolved_db, resolved_dialect, s)
                validate(sql, allowed, dialect=resolved_dialect, db_path=resolved_db)
                columns, rows, truncated = execute_validated(
                    sql,
                    db_path=resolved_db,
                    timeout_s=bounded_timeout,
                    max_rows=bounded_rows,
                    dialect=resolved_dialect,
                    settings=s,
                )
                return unified_payload(
                    status="ok",
                    dialect=resolved_dialect,
                    sql=sql,
                    columns=columns,
                    rows=[[_json_safe(v) for v in row] for row in rows],
                    truncated=truncated,
                )
            except (GuardrailError, TimeoutError, Exception) as e:
                return unified_payload(
                    status="failed",
                    dialect=resolved_dialect,
                    sql=sql,
                    error=str(e)[:500],
                    error_type=classify_guardrail_error(e),
                )

    @server.tool()
    def export_sql_to_parquet(
        sql: str,
        export_name: str,
        max_rows: int = DEFAULT_EXPORT_MAX_ROWS,
        max_bytes: int = DEFAULT_EXPORT_MAX_BYTES,
        max_uncompressed_bytes: int = DEFAULT_EXPORT_MAX_UNCOMPRESSED_BYTES,
        timeout_s: float = DEFAULT_EXPORT_TIMEOUT_S,
    ) -> dict:
        """Validate and stream a read-only SQL query to a bounded Parquet file under EXPORT_ROOT."""
        with redirect_prints_to_stderr():
            if resolved_export_root is None:
                return unified_payload(
                    status="failed",
                    dialect=resolved_dialect,
                    sql=sql,
                    error="EXPORT_ROOT is not configured",
                    error_type="EXPORT_NOT_CONFIGURED",
                )
            if not isinstance(sql, str) or not sql.strip():
                return unified_payload(
                    status="failed",
                    dialect=resolved_dialect,
                    sql=sql if isinstance(sql, str) else None,
                    error="SQL is empty",
                    error_type="SYNTAX_ERROR",
                )
            bounded_rows = max(1, min(int(max_rows), DEFAULT_EXPORT_MAX_ROWS))
            bounded_bytes = max(1, min(int(max_bytes), DEFAULT_EXPORT_MAX_BYTES))
            bounded_uncompressed = max(1, min(int(max_uncompressed_bytes), DEFAULT_EXPORT_MAX_UNCOMPRESSED_BYTES))
            bounded_timeout = max(0.1, min(float(timeout_s), DEFAULT_EXPORT_TIMEOUT_S))
            try:
                allowed = _allowed_tables_for(resolved_db, resolved_dialect, s)
                validate(sql, allowed, dialect=resolved_dialect, db_path=resolved_db)
                exported = export_sql_to_parquet_file(
                    sql,
                    export_root=resolved_export_root,
                    export_name=export_name,
                    db_path=resolved_db,
                    dialect=resolved_dialect,
                    settings=s,
                    max_rows=bounded_rows,
                    max_bytes=bounded_bytes,
                    max_uncompressed_bytes=bounded_uncompressed,
                    timeout_s=bounded_timeout,
                )
                return unified_payload(
                    status="ok",
                    dialect=resolved_dialect,
                    sql=sql,
                    columns=exported["columns"],
                    rows=[],
                    truncated=False,
                    row_count=exported["row_count"],
                    export_name=exported["export_name"],
                    file_name=exported["file_name"],
                    path=exported["path"],
                    size_bytes=exported["size_bytes"],
                    uncompressed_bytes=exported["uncompressed_bytes"],
                    sha256=exported["sha256"],
                )
            except ExportError as e:
                return unified_payload(
                    status="failed",
                    dialect=resolved_dialect,
                    sql=sql,
                    error=str(e)[:500],
                    error_type=e.error_type,
                )
            except (GuardrailError, TimeoutError, Exception) as e:
                return unified_payload(
                    status="failed",
                    dialect=resolved_dialect,
                    sql=sql,
                    error=str(e)[:500],
                    error_type=classify_guardrail_error(e),
                )

    if not resolved_disable_llm:
        graph = build_graph(
            llm or LazyLLMClient(),
            VARIANTS["gate"],
            db_path=resolved_db,
            semantic_path=resolved_semantic,
            dialect=resolved_dialect,
        )

        @server.tool()
        def query_sql_agent(question: str, thread_id: str | None = None) -> dict:
            """Answer one question with a read-only SQL query. Returns sql, a plain-English
            explanation, rows (capped at 500) and trace metadata, or status 'clarification_required'."""
            with redirect_prints_to_stderr():
                question = question.strip()
                if not question or len(question) > MAX_QUESTION_CHARS:
                    return unified_payload(
                        status="error",
                        dialect=resolved_dialect,
                        error=f"question must be 1-{MAX_QUESTION_CHARS} characters",
                        error_type="ValueError",
                    )
                try:
                    return ask(graph, question, "llm", thread_id)
                except Exception as e:  # missing .env, provider outage: report, don't crash the server
                    return unified_payload(
                        status="error",
                        dialect=resolved_dialect,
                        error=f"{type(e).__name__}: {str(e)[:300]}",
                        error_type=type(e).__name__,
                    )

    return server


def _default_mcp() -> MCPServer:
    # Keep import safe when `data/olist.duckdb` is absent (e.g., before running setup or in CLI tests).
    s = load_settings()
    if s.db_file.exists():
        return build_server()
    return MCPServer("nl-to-sql-agent")


mcp = _default_mcp()  # `mcp dev` looks for a module-level mcp / server / app


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    disable_llm = True if args.no_llm else None
    server = build_server(
        db_path=args.db,
        semantic_path=args.semantic,
        dialect=args.dialect,
        disable_llm=disable_llm,
        export_root=args.export_root,
    )
    server.run()  # stdio; nothing may print to stdout


if __name__ == "__main__":
    main()
