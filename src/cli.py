"""Dual-mode CLI for nl-to-sql-agent.

Zero-LLM commands (no API key required):
  nl2sql inspect-schema --db path/to/db.sqlite [--samples] [--format json|text]
  nl2sql run-sql --db path/to/db.sqlite --sql "SELECT count(*) FROM orders"
  echo "SELECT 1" | nl2sql run-sql --db path/to/db.sqlite --sql -

Full 5-node LangGraph mode:
  nl2sql ask --db path/to/db.sqlite --question "How many orders?" [--semantic sem.yaml] [--no-gate]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import yaml

from src.config import LLMClient, OpenAICompatibleClient
from src.db import detect_dialect, format_schema, inspect_schema
from src.graph import ask, build_graph, unified_payload
from src.guardrail import GuardrailError, execute_validated, validate
from src.nodes import Variant, _plain


def _emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _resolve_db(db_arg: str, dialect_arg: str | None) -> tuple[Path, str]:
    db_path = Path(db_arg)
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")
    dialect = detect_dialect(db_path, dialect_arg)
    return db_path, dialect


def _error_payload(
    exc: Exception,
    *,
    dialect: str | None = None,
    sql: str | None = None,
    status: str = "error",
) -> dict[str, Any]:
    return unified_payload(
        status=status,
        dialect=dialect,
        sql=sql,
        error=str(exc)[:1500],
        error_type=type(exc).__name__,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nl2sql",
        description="Read-only NL-to-SQL agent and deterministic SQL runner (DuckDB & SQLite).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_schema = sub.add_parser("inspect-schema", help="Inspect tables, columns, keys, and optional sample values (zero-LLM).")
    p_schema.add_argument("--db", required=True, help="Path to DuckDB or SQLite database file.")
    p_schema.add_argument("--dialect", choices=["duckdb", "sqlite"], default=None)
    p_schema.add_argument("--samples", action="store_true", help="Include bounded sample text literals.")
    p_schema.add_argument("--sample-limit", type=int, default=3)
    p_schema.add_argument("--semantic", default=None, help="Optional semantic layer YAML to include in JSON output.")
    p_schema.add_argument("--format", choices=["json", "text"], default="json")

    p_sql = sub.add_parser("run-sql", help="Validate and execute a single read-only SQL query (zero-LLM).")
    p_sql.add_argument("--db", required=True, help="Path to DuckDB or SQLite database file.")
    p_sql.add_argument("--sql", required=True, help="SQL query string, or '-' to read from stdin.")
    p_sql.add_argument("--dialect", choices=["duckdb", "sqlite"], default=None)
    p_sql.add_argument("--max-rows", type=int, default=None)
    p_sql.add_argument("--timeout", type=float, default=None)

    p_ask = sub.add_parser("ask", help="Run the LangGraph NL-to-SQL pipeline for a natural-language question.")
    p_ask.add_argument("--db", required=True, help="Path to DuckDB or SQLite database file.")
    p_ask.add_argument("--question", required=True, help="Natural-language question to answer.")
    p_ask.add_argument("--semantic", default=None, help="Optional semantic layer YAML path.")
    p_ask.add_argument("--dialect", choices=["duckdb", "sqlite"], default=None)
    p_ask.add_argument("--evidence", default=None, help="Optional per-question hint/evidence string.")
    p_ask.add_argument("--no-gate", action="store_true", help="Disable the upfront ambiguity gate.")
    p_ask.add_argument("--no-repair", action="store_true", help="Disable the retry/repair loop.")
    p_ask.add_argument("--thread-id", default=None)

    return parser


def _cmd_inspect_schema(args: argparse.Namespace) -> int:
    dialect: str | None = args.dialect
    try:
        db_path, dialect = _resolve_db(args.db, args.dialect)
        info = inspect_schema(
            db_path,
            dialect=dialect,
            sample_values=args.samples,
            sample_limit=max(1, args.sample_limit),
        )
        semantic_layer = None
        if args.semantic:
            sem_path = Path(args.semantic)
            if not sem_path.exists():
                raise FileNotFoundError(f"Semantic file not found: {sem_path}")
            semantic_layer = yaml.safe_load(sem_path.read_text(encoding="utf-8"))
        if args.format == "text":
            sys.stdout.write(format_schema(info) + "\n")
            return 0
        payload = unified_payload(
            status="ok",
            dialect=dialect,
            tables=info["tables"],
            schema_text=format_schema(info),
            semantic_layer=semantic_layer,
        )
        _emit_json(payload)
        return 0
    except Exception as exc:
        _emit_json(_error_payload(exc, dialect=dialect))
        return 1


def _cmd_run_sql(args: argparse.Namespace) -> int:
    dialect: str | None = args.dialect
    sql: str | None = None
    try:
        sql = sys.stdin.read() if args.sql == "-" else args.sql
        db_path, dialect = _resolve_db(args.db, args.dialect)
        info = inspect_schema(db_path, dialect=dialect)
        allowed = frozenset(t["name"].lower() for t in info["tables"])
        validate(sql, allowed, dialect=dialect, db_path=db_path)
        columns, rows, truncated = execute_validated(
            sql,
            db_path=db_path,
            timeout_s=args.timeout,
            max_rows=args.max_rows,
            dialect=dialect,
        )
        payload = unified_payload(
            status="ok",
            dialect=dialect,
            sql=sql,
            columns=columns,
            rows=[[_plain(v) for v in row] for row in rows],
            truncated=truncated,
        )
        _emit_json(payload)
        return 0
    except GuardrailError as exc:
        _emit_json(_error_payload(exc, dialect=dialect, sql=sql, status="failed"))
        return 1
    except Exception as exc:
        _emit_json(_error_payload(exc, dialect=dialect, sql=sql, status="error"))
        return 1


def _cmd_ask(args: argparse.Namespace, llm: LLMClient | None = None) -> int:
    dialect: str | None = args.dialect
    try:
        db_path, dialect = _resolve_db(args.db, args.dialect)
        semantic_path: Path | None = None
        if args.semantic:
            semantic_path = Path(args.semantic)
            if not semantic_path.exists():
                raise FileNotFoundError(f"Semantic file not found: {semantic_path}")
        variant = Variant(
            semantic=semantic_path is not None,
            repair=not args.no_repair,
            gate=not args.no_gate,
        )
        graph = build_graph(
            llm or OpenAICompatibleClient(),
            variant=variant,
            db_path=db_path,
            semantic_path=semantic_path,
            dialect=dialect,
        )
        res = ask(
            graph,
            args.question,
            caller_type="llm",
            thread_id=args.thread_id,
            evidence=args.evidence,
        )
        _emit_json(res)
        return 0 if res["status"] in ("ok", "clarification_required") else 1
    except Exception as exc:
        _emit_json(_error_payload(exc, dialect=dialect, status="error"))
        return 1


def main(argv: Sequence[str] | None = None, *, llm: LLMClient | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        # argparse already printed usage/error to stderr when exit code != 0
        return int(exc.code) if isinstance(exc.code, int) else 1

    if args.command == "inspect-schema":
        return _cmd_inspect_schema(args)
    if args.command == "run-sql":
        return _cmd_run_sql(args)
    if args.command == "ask":
        return _cmd_ask(args, llm=llm)
    _emit_json(_error_payload(ValueError(f"Unknown command: {args.command}")))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
