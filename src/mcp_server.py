"""Thin MCP stdio wrapper around the agent: two tools, always caller_type="llm".

  uv run mcp dev src/mcp_server.py
  uv run python src/mcp_server.py --db path/to/db.sqlite --semantic path/to/sem.yaml --dialect sqlite
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work

import yaml
from mcp.server import MCPServer

from src.config import LazyLLMClient, LLMClient, get_settings
from src.db import detect_dialect, format_schema, inspect_schema
from src.graph import ask, build_graph, unified_payload
from src.nodes import VARIANTS

MAX_QUESTION_CHARS = 2000


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run the nl-to-sql-agent MCP stdio server.")
    ap.add_argument("--db", type=Path, default=None, help="Database path (defaults to DB_PATH env var).")
    ap.add_argument("--semantic", type=Path, default=None, help="Optional semantic layer YAML (defaults to SEMANTIC_PATH env var).")
    ap.add_argument("--dialect", choices=["duckdb", "sqlite"], default=None, help="Database dialect (defaults to DIALECT env var or file suffix).")
    return ap.parse_args(argv)


def build_server(
    llm: LLMClient | None = None,
    db_path: Path | None = None,
    semantic_path: Path | None = None,
    dialect: str | None = None,
) -> MCPServer:
    s = get_settings()
    resolved_db = db_path if db_path is not None else s.db_file
    resolved_semantic = semantic_path if semantic_path is not None else s.semantic_file
    resolved_dialect = detect_dialect(resolved_db, dialect or s.dialect)

    server = MCPServer(
        "nl-to-sql-agent",
        instructions=(
            f"Read-only analytics over the configured {resolved_dialect} database. Call "
            "inspect_database_schema first. query_sql_agent never blocks: if the question is "
            "ambiguous it returns status 'clarification_required' with choices, and you ask "
            "again with a more precise question."
        ),
    )
    graph = build_graph(
        llm or LazyLLMClient(),
        VARIANTS["gate"],
        db_path=resolved_db,
        semantic_path=resolved_semantic,
        dialect=resolved_dialect,
    )

    @server.tool()
    def inspect_database_schema() -> dict:
        """Compact table schema plus optional business definitions, if configured."""
        info = inspect_schema(resolved_db, dialect=resolved_dialect)
        tables = format_schema(info).splitlines()
        semantic_layer = (
            yaml.safe_load(resolved_semantic.read_text(encoding="utf-8"))
            if resolved_semantic and resolved_semantic.exists()
            else None
        )
        return {
            "dialect": resolved_dialect,
            "tables": tables,
            "semantic_layer": semantic_layer,
        }

    @server.tool()
    def query_sql_agent(question: str, thread_id: str | None = None) -> dict:
        """Answer one question with a read-only SQL query. Returns sql, a plain-English
        explanation, rows (capped at 500) and trace metadata, or status 'clarification_required'."""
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
    s = get_settings()
    if s.db_file.exists():
        return build_server()
    return MCPServer("nl-to-sql-agent")


mcp = _default_mcp()  # `mcp dev` looks for a module-level mcp / server / app


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    server = build_server(db_path=args.db, semantic_path=args.semantic, dialect=args.dialect)
    server.run()  # stdio; nothing may print to stdout


if __name__ == "__main__":
    main()
