"""TDD tests for Task 1: zero-LLM MCP mode, run_sql, bounded Parquet export,
sample capping, safe semantic YAML loading, isolated 0700 DuckDB temp dir,
and stdout redirection."""
from __future__ import annotations

import asyncio
import hashlib
import io
import os
import sqlite3
import stat
from pathlib import Path

import duckdb
import pytest

from src import config, db, guardrail, mcp_server


def _make_sqlite_db(path: Path, row_count: int = 10) -> Path:
    con = sqlite3.connect(str(path))
    try:
        con.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, amount REAL)")
        con.executemany(
            "INSERT INTO items (id, name, amount) VALUES (?, ?, ?)",
            [(i, f"item_{i}", float(i) * 1.5) for i in range(1, row_count + 1)],
        )
        con.commit()
    finally:
        con.close()
    return path


def _make_duckdb_db(path: Path, row_count: int = 10) -> Path:
    con = duckdb.connect(str(path))
    try:
        con.execute("CREATE TABLE items (id INTEGER, name VARCHAR, amount DOUBLE)")
        con.executemany(
            "INSERT INTO items VALUES (?, ?, ?)",
            [(i, f"item_{i}", float(i) * 1.5) for i in range(1, row_count + 1)],
        )
    finally:
        con.close()
    return path


def _list_tool_names(server) -> set[str]:
    tools = asyncio.run(server.list_tools())
    return {t.name for t in tools}


def _call_tool(server, name: str, args: dict | None = None) -> dict:
    import json

    result = asyncio.run(server.call_tool(name, args or {}))
    if isinstance(result, dict):
        return result
    # FastMCP / MCPServer v2 may return tuple(content_blocks, structured) or list[TextContent]
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        return result[1]
    if hasattr(result, "structured_content") and result.structured_content:
        return result.structured_content
    if hasattr(result, "structuredContent") and result.structuredContent:
        return result.structuredContent
    blocks = result.content if hasattr(result, "content") else (result[0] if isinstance(result, tuple) else result)
    if isinstance(blocks, list) and blocks:
        text = getattr(blocks[0], "text", None)
        if text is not None:
            return json.loads(text)
    raise AssertionError(f"Unexpected call_tool return format: {type(result)!r} {result!r}")


def _verify_parquet_file(path: Path, expected_rows: int) -> None:
    data = path.read_bytes()
    assert data[:4] == b"PAR1", "missing Parquet header magic"
    assert data[-4:] == b"PAR1", "missing Parquet footer magic"
    con = duckdb.connect(":memory:")
    try:
        count = con.execute("SELECT COUNT(*) FROM read_parquet(?)", [str(path)]).fetchone()[0]
    finally:
        con.close()
    assert count == expected_rows


def test_no_llm_mode_skips_env_and_hides_query_sql_agent(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("LLM_API_KEY=secret-test\nLLM_MODEL=fake-model\n", encoding="utf-8")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("MCP_DISABLE_LLM", raising=False)
    config.get_settings.cache_clear()

    db_path = _make_sqlite_db(tmp_path / "test.sqlite", row_count=5)
    export_root = tmp_path / "exports"
    export_root.mkdir()

    loaded = config.load_settings(load_env_file=False)
    assert loaded.llm_api_key.get_secret_value() == ""
    assert loaded.mcp_disable_llm is True

    server = mcp_server.build_server(
        db_path=db_path,
        dialect="sqlite",
        disable_llm=True,
        export_root=export_root,
    )
    assert getattr(server, "_nl2sql_settings").llm_api_key.get_secret_value() == ""
    names = _list_tool_names(server)
    assert "query_sql_agent" not in names
    assert {"inspect_database_schema", "run_sql", "export_sql_to_parquet"}.issubset(names)

    # Also verify MCP_DISABLE_LLM=true env var disables env loading & blanks key
    monkeypatch.setenv("MCP_DISABLE_LLM", "true")
    monkeypatch.setenv("LLM_API_KEY", "env-secret-should-be-blanked")
    loaded_env = config.load_settings(load_env_file=True)
    assert loaded_env.llm_api_key.get_secret_value() == ""
    assert loaded_env.mcp_disable_llm is True


def test_run_sql_readonly_and_policy_error_type(tmp_path: Path):
    db_path = _make_sqlite_db(tmp_path / "shop.sqlite", row_count=5)
    server = mcp_server.build_server(db_path=db_path, dialect="sqlite", disable_llm=True)

    ok = _call_tool(server, "run_sql", {"sql": "SELECT id, name FROM items ORDER BY id"})
    assert ok["status"] == "ok"
    assert ok["columns"] == ["id", "name"]
    assert ok["rows"] == [[1, "item_1"], [2, "item_2"], [3, "item_3"], [4, "item_4"], [5, "item_5"]]
    assert ok["row_count"] == 5
    assert ok["truncated"] is False

    blocked_queries = [
        "DELETE FROM items WHERE id = 1",
        "ATTACH DATABASE ':memory:' AS other",
        "SELECT read_text('.env')",
        "SELECT name FROM sqlite_master",
    ]
    for bad_sql in blocked_queries:
        res = _call_tool(server, "run_sql", {"sql": bad_sql})
        assert res["status"] == "failed", f"Expected failed for {bad_sql!r}, got {res!r}"
        assert res["error_type"] in {"POLICY_DENIED", "DISALLOWED_OPERATION"}, (
            f"Unexpected error_type for {bad_sql!r}: {res['error_type']!r}"
        )

    # Syntax errors remain distinguishable from policy errors
    syn = _call_tool(server, "run_sql", {"sql": "SELECT FROM WHERE"})
    assert syn["status"] == "failed"
    assert syn["error_type"] == "SYNTAX_ERROR"


@pytest.mark.parametrize("dialect", ["sqlite", "duckdb"])
def test_export_sql_to_parquet_over_500_rows_and_sha256(tmp_path: Path, dialect: str):
    export_root = tmp_path / "exports"
    export_root.mkdir()
    if dialect == "sqlite":
        db_path = _make_sqlite_db(tmp_path / "big.sqlite", row_count=1200)
    else:
        db_path = _make_duckdb_db(tmp_path / "big.duckdb", row_count=1200)

    server = mcp_server.build_server(
        db_path=db_path,
        dialect=dialect,
        disable_llm=True,
        export_root=export_root,
    )
    res = _call_tool(
        server,
        "export_sql_to_parquet",
        {"sql": "SELECT id, name, amount FROM items ORDER BY id", "export_name": f"items_{dialect}"},
    )
    assert res["status"] == "ok", res
    assert res["row_count"] == 1200
    assert res["truncated"] is False
    assert res["columns"] == ["id", "name", "amount"]
    out_path = export_root / f"items_{dialect}.parquet"
    assert out_path.exists()
    _verify_parquet_file(out_path, 1200)
    recomputed = hashlib.sha256(out_path.read_bytes()).hexdigest()
    assert res["sha256"] == recomputed
    assert res["size_bytes"] == out_path.stat().st_size


def test_export_rejects_traversal_collision_symlink_and_overflow(tmp_path: Path):
    export_root = tmp_path / "exports"
    export_root.mkdir()
    db_path = _make_sqlite_db(tmp_path / "big.sqlite", row_count=120)

    # Add wide string table to test max_uncompressed_bytes abort before buffering
    con = sqlite3.connect(str(db_path))
    try:
        con.execute("CREATE TABLE wide (id INTEGER, payload TEXT)")
        con.executemany(
            "INSERT INTO wide (id, payload) VALUES (?, ?)",
            [(i, "x" * 200) for i in range(1, 51)],
        )
        con.commit()
    finally:
        con.close()

    server = mcp_server.build_server(
        db_path=db_path,
        dialect="sqlite",
        disable_llm=True,
        export_root=export_root,
    )

    # Path traversal rejected
    trav = _call_tool(
        server,
        "export_sql_to_parquet",
        {"sql": "SELECT id FROM items", "export_name": "../evil"},
    )
    assert trav["status"] == "failed"
    assert not (tmp_path / "evil.parquet").exists()

    # Valid export then collision -> EXPORT_EXISTS
    first = _call_tool(
        server,
        "export_sql_to_parquet",
        {"sql": "SELECT id FROM items", "export_name": "dup_test"},
    )
    assert first["status"] == "ok", first
    second = _call_tool(
        server,
        "export_sql_to_parquet",
        {"sql": "SELECT id FROM items", "export_name": "dup_test"},
    )
    assert second["status"] == "failed"
    assert second["error_type"] == "EXPORT_EXISTS"

    # Pre-existing symlink target refused without modifying symlink destination
    victim = tmp_path / "victim.txt"
    victim.write_text("DO_NOT_OVERWRITE", encoding="utf-8")
    symlink_path = export_root / "sym_target.parquet"
    symlink_path.symlink_to(victim)
    sym_res = _call_tool(
        server,
        "export_sql_to_parquet",
        {"sql": "SELECT id FROM items", "export_name": "sym_target"},
    )
    assert sym_res["status"] == "failed"
    assert victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"
    assert symlink_path.is_symlink()

    # max_rows overflow returns OUTPUT_TOO_LARGE and cleans up temp file
    over_rows = _call_tool(
        server,
        "export_sql_to_parquet",
        {"sql": "SELECT id, name FROM items", "export_name": "too_many", "max_rows": 50},
    )
    assert over_rows["status"] == "failed"
    assert over_rows["error_type"] == "OUTPUT_TOO_LARGE"
    assert not (export_root / "too_many.parquet").exists()
    assert list(export_root.glob("*.tmp")) == []

    # max_uncompressed_bytes aborts wide-string export before buffering
    over_bytes = _call_tool(
        server,
        "export_sql_to_parquet",
        {
            "sql": "SELECT id, payload FROM wide",
            "export_name": "too_wide",
            "max_uncompressed_bytes": 1024,
        },
    )
    assert over_bytes["status"] == "failed"
    assert over_bytes["error_type"] == "OUTPUT_TOO_LARGE"
    assert not (export_root / "too_wide.parquet").exists()
    assert list(export_root.glob("*.tmp")) == []


def test_inspect_schema_samples_bounded_and_yaml_capped(tmp_path: Path):
    db_path = tmp_path / "samples.sqlite"
    con = sqlite3.connect(str(db_path))
    try:
        con.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)")
        con.executemany(
            "INSERT INTO notes (id, body) VALUES (?, ?)",
            [
                (1, "alpha\x00\x07\n\r\tbeta"),
                (2, "b" * 200),
                (3, "gamma\x1b[31mred"),
                (4, "delta_fourth"),
                (5, "epsilon_fifth"),
            ],
        )
        # Create many tables to verify schema_truncated
        for i in range(210):
            con.execute(f"CREATE TABLE t_{i:03d} (col_{i:03d} TEXT)")
        con.commit()
    finally:
        con.close()

    # Test safe_load_semantic_yaml on oversized file and symlink
    big_yaml = tmp_path / "big.yaml"
    big_yaml.write_text("k: " + ("a" * 270_000), encoding="utf-8")
    with pytest.raises(ValueError):
        mcp_server.safe_load_semantic_yaml(big_yaml)

    real_yaml = tmp_path / "real.yaml"
    real_yaml.write_text("metrics:\n  rev: sum(amount)\n", encoding="utf-8")
    link_yaml = tmp_path / "link.yaml"
    link_yaml.symlink_to(real_yaml)
    with pytest.raises(ValueError):
        mcp_server.safe_load_semantic_yaml(link_yaml)

    assert mcp_server.safe_load_semantic_yaml(real_yaml) == {"metrics": {"rev": "sum(amount)"}}
    assert mcp_server.safe_load_semantic_yaml(tmp_path / "missing.yaml") is None

    server = mcp_server.build_server(
        db_path=db_path,
        semantic_path=big_yaml,
        dialect="sqlite",
        disable_llm=True,
    )
    info = _call_tool(server, "inspect_database_schema", {"samples": True})
    assert info["dialect"] == "sqlite"
    assert info["schema_truncated"] is True
    assert info["semantic_layer"] is None

    col_samples = info.get("column_samples", {})
    assert "notes.body" in col_samples
    vals = col_samples["notes.body"]
    assert len(vals) <= 3
    for v in vals:
        assert len(v) <= 80
        assert not any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in v)


def test_duckdb_temp_dir_isolated_0700():
    tmp = db._duckdb_temp_dir()
    assert tmp.exists()
    assert tmp.name != "nl-to-sql-agent-duckdb-tmp"
    assert tmp.name.startswith("nl2sql_tmp_")
    mode = stat.S_IMODE(tmp.stat().st_mode)
    assert mode == 0o700, f"Expected mode 0o700, got {oct(mode)}"


def test_stdout_redirect_protects_json_rpc():
    import sys

    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    try:
        sys.stdout = captured_stdout
        sys.stderr = captured_stderr
        with mcp_server.redirect_prints_to_stderr():
            print("NOISE_SHOULD_GO_TO_STDERR")
    finally:
        sys.stdout, sys.stderr = old_out, old_err

    assert captured_stdout.getvalue() == ""
    assert "NOISE_SHOULD_GO_TO_STDERR" in captured_stderr.getvalue()
