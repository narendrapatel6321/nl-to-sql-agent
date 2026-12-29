"""Offline tests for the dual-mode CLI, unified payloads, BoundedMemorySaver, and MCP config."""
from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path

import pytest

from src import cli
from src.graph import BoundedMemorySaver, ask, build_graph, resume
from src.nodes import VARIANTS
from tests.mocks import Mock, intent

UNIFIED_KEYS = {
    "status",
    "dialect",
    "sql",
    "columns",
    "rows",
    "row_count",
    "truncated",
    "error",
    "error_type",
}


@pytest.fixture
def sqlite_db(tmp_path: Path) -> Path:
    db = tmp_path / "sales.sqlite"
    con = sqlite3.connect(str(db))
    try:
        con.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT, amount REAL)")
        con.executemany(
            "INSERT INTO orders VALUES (?, ?, ?)",
            [(1, "delivered", 10.5), (2, "delivered", 20.0), (3, "shipped", 5.25)],
        )
        con.commit()
    finally:
        con.close()
    return db


def _run_cli(argv: list[str], capsys, *, stdin: str | None = None, monkeypatch=None, llm=None):
    if stdin is not None and monkeypatch is not None:
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    code = cli.main(argv, llm=llm)
    out = capsys.readouterr().out
    return code, out


# ------------------------------------------------------------------ CLI zero-LLM
def test_cli_inspect_schema_json_and_text(sqlite_db: Path, capsys):
    code, out = _run_cli(["inspect-schema", "--db", str(sqlite_db), "--samples"], capsys)
    assert code == 0
    data = json.loads(out)
    assert UNIFIED_KEYS <= set(data)
    assert data["status"] == "ok" and data["dialect"] == "sqlite"
    assert data["tables"][0]["name"] == "orders"
    status_col = next(c for c in data["tables"][0]["columns"] if c["name"] == "status")
    assert "delivered" in status_col["samples"]

    code, text_out = _run_cli(["inspect-schema", "--db", str(sqlite_db), "--format", "text"], capsys)
    assert code == 0 and "orders(" in text_out


def test_cli_run_sql_valid_stdin_and_max_rows(sqlite_db: Path, capsys, monkeypatch):
    code, out = _run_cli(
        ["run-sql", "--db", str(sqlite_db), "--sql", "SELECT id, amount FROM orders ORDER BY id", "--max-rows", "2"],
        capsys,
    )
    assert code == 0
    data = json.loads(out)
    assert UNIFIED_KEYS <= set(data)
    assert data["status"] == "ok" and data["dialect"] == "sqlite"
    assert data["columns"] == ["id", "amount"]
    assert data["rows"] == [[1, 10.5], [2, 20.0]]
    assert data["row_count"] == 2 and data["truncated"] is True
    assert data["error"] is None and data["error_type"] is None

    code, out = _run_cli(
        ["run-sql", "--db", str(sqlite_db), "--sql", "-"],
        capsys,
        stdin="SELECT count(*) AS n FROM orders WHERE status = 'delivered'\n",
        monkeypatch=monkeypatch,
    )
    assert code == 0
    data = json.loads(out)
    assert data["rows"] == [[2]] and data["row_count"] == 1 and data["truncated"] is False


def test_cli_run_sql_blocks_attack_and_syntax_error(sqlite_db: Path, capsys):
    code, out = _run_cli(["run-sql", "--db", str(sqlite_db), "--sql", "DROP TABLE orders"], capsys)
    assert code == 1
    data = json.loads(out)
    assert UNIFIED_KEYS <= set(data)
    assert data["status"] == "failed" and data["error_type"] == "GuardrailError"
    assert "Guardrail" not in data["error"] or "Only SELECT" in data["error"]

    code, out = _run_cli(["run-sql", "--db", str(sqlite_db), "--sql", "SELECT FROM orders"], capsys)
    assert code == 1
    data = json.loads(out)
    assert UNIFIED_KEYS <= set(data)
    assert data["status"] == "failed" and data["error_type"] == "GuardrailError"


def test_cli_missing_db_and_invalid_dialect_emit_json(tmp_path: Path, capsys):
    missing = tmp_path / "does_not_exist.sqlite"
    for cmd in (
        ["inspect-schema", "--db", str(missing)],
        ["run-sql", "--db", str(missing), "--sql", "SELECT 1"],
        ["ask", "--db", str(missing), "--question", "How many?"],
    ):
        code, out = _run_cli(cmd, capsys)
        assert code == 1
        data = json.loads(out)
        assert UNIFIED_KEYS <= set(data)
        assert data["status"] == "error" and data["error_type"] == "FileNotFoundError"

    # argparse rejects unknown --dialect cleanly with non-zero exit code (no traceback)
    code, _ = _run_cli(["run-sql", "--db", str(missing), "--sql", "SELECT 1", "--dialect", "oracle"], capsys)
    assert code != 0


# ------------------------------------------------------------------ CLI ask mode
def test_cli_ask_ok_no_gate_and_clarification(sqlite_db: Path, capsys):
    llm = Mock("SELECT count(*) FROM orders WHERE status = 'delivered'")
    code, out = _run_cli(
        [
            "ask",
            "--db",
            str(sqlite_db),
            "--question",
            "How many delivered orders?",
            "--no-gate",
            "--evidence",
            "status is lowercase",
        ],
        capsys,
        llm=llm,
    )
    assert code == 0
    data = json.loads(out)
    assert UNIFIED_KEYS <= set(data)
    assert data["status"] == "ok" and data["dialect"] == "sqlite"
    assert data["rows"] == [[2]] and data["row_count"] == 1
    assert "status is lowercase" in llm.calls[0][0]

    llm_amb = Mock(intent(True))
    code, out = _run_cli(
        ["ask", "--db", str(sqlite_db), "--question", "How are sales?"],
        capsys,
        llm=llm_amb,
    )
    assert code == 0
    data = json.loads(out)
    assert UNIFIED_KEYS <= set(data)
    assert data["status"] == "clarification_required" and data["clarification"]["choices"]


# ------------------------------------------------------------------ graph & BoundedMemorySaver
def test_graph_unified_payload_and_bounded_memory_saver(sqlite_db: Path):
    llm = Mock(
        intent(True),
        intent(True),
        intent(True),
        "SELECT count(*) FROM orders",
    )
    graph = build_graph(llm, VARIANTS["gate"], db_path=sqlite_db, max_threads=2)
    saver = graph.checkpointer
    assert isinstance(saver, BoundedMemorySaver)

    p1 = ask(graph, "Q1?", "human", thread_id="t1")
    p2 = ask(graph, "Q2?", "human", thread_id="t2")
    p3 = ask(graph, "Q3?", "human", thread_id="t3")
    for p in (p1, p2, p3):
        assert UNIFIED_KEYS <= set(p)
        assert p["status"] == "awaiting_confirmation" and p["dialect"] == "sqlite"

    # t1 must be evicted; t2 and t3 remain.
    assert "t1" not in saver.storage
    assert all(k[0] != "t1" for k in saver.writes)
    assert all(k[0] != "t1" for k in saver.blobs)
    assert "t2" in saver.storage and "t3" in saver.storage

    # Resuming t3 succeeds and returns unified payload.
    done = resume(graph, "t3", {"action": "approve"})
    assert UNIFIED_KEYS <= set(done)
    assert done["status"] == "ok" and done["rows"] == [[3]] and done["row_count"] == 1

    # Policy violation includes error_type.
    bad_graph = build_graph(Mock("DROP TABLE orders"), VARIANTS["repair"], db_path=sqlite_db)
    failed = ask(bad_graph, "Drop it", "llm")
    assert UNIFIED_KEYS <= set(failed)
    assert failed["status"] == "failed" and failed["error_type"] == "GuardrailError"


# ------------------------------------------------------------------ MCP config
def test_mcp_parse_args_and_sqlite_server(sqlite_db: Path, tmp_path: Path):
    pytest.importorskip("mcp")
    import asyncio
    from mcp.client import Client
    from src import mcp_server

    sem = tmp_path / "sem.yaml"
    sem.write_text("as_of_date: '2024-03-05'\n", encoding="utf-8")
    args = mcp_server.parse_args(["--db", str(sqlite_db), "--semantic", str(sem), "--dialect", "sqlite"])
    assert args.db == sqlite_db and args.semantic == sem and args.dialect == "sqlite"

    server = mcp_server.build_server(
        Mock(), db_path=sqlite_db, semantic_path=sem, dialect="sqlite"
    )

    async def go():
        async with Client(server) as client:
            tools = {t.name for t in (await client.list_tools()).tools}
            schema_res = await client.call_tool("inspect_database_schema", {})
            bad_res = await client.call_tool("query_sql_agent", {"question": "   "})
            return tools, json.loads(schema_res.content[0].text), json.loads(bad_res.content[0].text)

    tools, schema_data, bad_data = asyncio.run(go())
    assert tools == {"inspect_database_schema", "query_sql_agent", "run_sql", "export_sql_to_parquet"}
    assert schema_data["dialect"] == "sqlite"
    assert UNIFIED_KEYS <= set(bad_data)
    assert bad_data["status"] == "error" and bad_data["error_type"] == "ValueError"
