"""Offline tests for SQLite/DuckDB engines, guardrail checks, and scorer fixes."""
from __future__ import annotations

import datetime as dt
import math
import sqlite3
import tempfile
import time
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest
import sqlglot

from evals.scorer import results_match
from src.config import ROOT
from src.db import (
    connect_readonly,
    connect_sqlite_readonly,
    detect_dialect,
    format_schema,
    inspect_schema,
    list_tables,
    run_query,
)
from src.graph import ask, build_graph
from src.guardrail import GuardrailError, safe_execute, validate
from src.nodes import VARIANTS, _plain, literal_mismatches, parse_interpretation
from src.prompts import system_prompt
from tests.mocks import Mock, intent


# ------------------------------------------------------------------ fixtures
@pytest.fixture
def sqlite_db(tmp_path: Path) -> Path:
    # Deliberately include a space in the filename to verify URI encoding.
    db_dir = tmp_path / "my bench"
    db_dir.mkdir()
    db = db_dir / "shop data.sqlite"
    con = sqlite3.connect(str(db))
    try:
        con.execute("PRAGMA foreign_keys = ON")
        con.execute(
            """CREATE TABLE Customers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                city TEXT NOT NULL
            )"""
        )
        con.execute(
            """CREATE TABLE Orders (
                order_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                amount REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES Customers(id)
            )"""
        )
        con.executemany(
            "INSERT INTO Customers VALUES (?, ?, ?)",
            [(1, "Alice", "sao paulo"), (2, "Bob", "rio"), (3, "Cara", "curitiba")],
        )
        con.executemany(
            "INSERT INTO Orders VALUES (?, ?, ?, ?, ?)",
            [
                (10, 1, "delivered", 100.5, "2024-01-15"),
                (11, 1, "shipped", 50.0, "2024-02-20"),
                (12, 2, "delivered", 75.25, "2024-03-05"),
            ],
        )
        con.commit()
    finally:
        con.close()
    return db


@pytest.fixture
def mixed_case_duckdb(tmp_path: Path) -> Path:
    db = tmp_path / "mixed.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute('CREATE TABLE "Orders" ("OrderID" INT, "OrderStatus" VARCHAR)')
        con.execute("""INSERT INTO "Orders" VALUES (1, 'delivered'), (2, 'shipped')""")
    return db


# ------------------------------------------------------- prompts & scorer fixes
def test_baseline_prompt_does_not_leak_as_of_date():
    semantic_path = ROOT / "data" / "semantic_layer.yaml"
    baseline = system_prompt("orders(id INT)", "schema", semantic_path)
    semantic = system_prompt("orders(id INT)", "semantic", semantic_path)
    assert "2018-08-31" not in baseline
    assert "Business definitions" not in baseline
    assert "2018-08-31" in semantic
    assert "Business definitions" in semantic


def test_parse_interpretation_handles_prose_and_fences():
    noisy = (
        "Note {ignore me}\n"
        "```json\n"
        '{"confidence": 0.9, "needs_confirmation": false, "paraphrased_spec": "Count rows", '
        '"assumptions_made": [], "clarifying_choices": null, "resolved_query": "Count rows"}\n'
        "```\n"
        "Trailing {not json}"
    )
    parsed = parse_interpretation(noisy)
    assert parsed is not None
    assert parsed.needs_confirmation is False
    assert parsed.paraphrased_spec == "Count rows"


def test_plain_handles_bytes_nonfinite_and_nested():
    out = _plain({
        "a": Decimal("1.5"),
        "b": float("nan"),
        "c": float("inf"),
        "d": b"\x0f\x10",
        "e": [Decimal("2.0"), dt.date(2024, 1, 2)],
    })
    assert out == {"a": 1.5, "b": None, "c": None, "d": "0f10", "e": [2.0, "2024-01-02"]}


def test_literal_mismatches_mixed_case_duckdb(mixed_case_duckdb: Path):
    sql = """SELECT count(*) FROM "Orders" WHERE "OrderStatus" = 'Delivered'"""
    tree = sqlglot.parse_one(sql, read="duckdb")
    hints = literal_mismatches(tree, mixed_case_duckdb, frozenset({"orders"}), dialect="duckdb")
    assert hints and "Stored spelling: 'delivered'" in hints[0]


def test_scorer_handles_10_columns_quickly_and_nan():
    # 10 columns would hang with O(k!) permutations (10! = 3.6M).
    gold = [(i, f"s{i}", float(i) * 1.5, i % 2 == 0, f"c{i}", i + 10, i * 2, f"d{i}", None, float("nan")) for i in range(15)]
    perm = [9, 3, 1, 7, 0, 5, 2, 8, 4, 6]
    pred = [tuple(row[i] for i in perm) for row in reversed(gold)]

    t0 = time.perf_counter()
    assert results_match(gold, pred, 10, 10, ordered=False)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"scorer too slow: {elapsed:.2f}s"

    assert results_match([(float("nan"), 1)], [(1, float("nan"))], 2, 2, ordered=False)
    assert not results_match([(1,)], [(True,)], 1, 1, ordered=False)
    assert results_match([(1, 10.001), (2, 20.0)], [(2, 20.0), (1, 10.0)], 2, 2, ordered=False)


# ------------------------------------------------------- dialect & SQLite engine
def test_detect_dialect():
    assert detect_dialect(Path("foo.sqlite")) == "sqlite"
    assert detect_dialect(Path("foo.sqlite3")) == "sqlite"
    assert detect_dialect(Path("foo.db")) == "sqlite"
    assert detect_dialect(Path("foo.duckdb")) == "duckdb"
    assert detect_dialect(Path("foo.unknown"), dialect="sqlite") == "sqlite"
    with pytest.raises(ValueError):
        detect_dialect(Path("foo.duckdb"), dialect="oracle")


def test_duckdb_temp_dir_not_next_to_db(mixed_case_duckdb: Path):
    con = connect_readonly(mixed_case_duckdb)
    try:
        tmp_dir = con.execute("SELECT current_setting('temp_directory')").fetchone()[0]
    finally:
        con.close()
    assert not (mixed_case_duckdb.parent / ".tmp").exists()
    assert Path(tmp_dir).resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())


def test_sqlite_schema_introspection_and_fks(sqlite_db: Path):
    info = inspect_schema(sqlite_db, sample_values=True, sample_limit=3)
    assert info["dialect"] == "sqlite"
    by_name = {t["name"]: t for t in info["tables"]}
    assert set(by_name) == {"Customers", "Orders"}
    assert by_name["Orders"]["foreign_keys"] == [{"from": "customer_id", "table": "Customers", "to": "id"}]
    assert by_name["Orders"]["primary_key"] == ["order_id"]
    status_col = next(c for c in by_name["Orders"]["columns"] if c["name"] == "status")
    assert "delivered" in status_col["samples"]

    formatted = format_schema(info)
    assert "FK: customer_id -> Customers.id" in formatted
    assert "PK: order_id" in formatted


@pytest.mark.parametrize("bad_sql", [
    "INSERT INTO Customers VALUES (99, 'X', 'y')",
    "DELETE FROM Orders",
    "DROP TABLE Orders",
    "CREATE TABLE Hack (x INT)",
    "PRAGMA table_info(Orders)",
    "ATTACH ':memory:' AS extra",
    "SELECT name FROM sqlite_master",
    "SELECT name FROM sqlite_schema",
    "SELECT load_extension('evil')",
    "SELECT readfile('/etc/passwd')",
    "SELECT 1; DROP TABLE Orders",
    "",
])
def test_sqlite_guardrail_blocks_attacks(sqlite_db: Path, bad_sql: str):
    allowed = frozenset({"customers", "orders"})
    with pytest.raises(GuardrailError):
        validate(bad_sql, allowed, dialect="sqlite", db_path=sqlite_db)


def test_empty_sql_is_repairable(sqlite_db: Path):
    with pytest.raises(GuardrailError) as exc:
        validate("   ", frozenset({"orders"}), dialect="sqlite", db_path=sqlite_db)
    assert exc.value.repairable is True


def test_sqlite_lockdown_blocks_writes_and_system_tables(sqlite_db: Path):
    con = connect_sqlite_readonly(sqlite_db)
    try:
        for sql in (
            "INSERT INTO Customers VALUES (99, 'X', 'y')",
            "DROP TABLE Orders",
            "SELECT name FROM sqlite_master",
            "PRAGMA table_info(Orders)",
        ):
            with pytest.raises(sqlite3.DatabaseError):
                con.execute(sql).fetchall()
        # Legitimate query still succeeds.
        cols, rows, truncated = run_query(con, "SELECT order_id FROM Orders ORDER BY order_id", max_rows=2)
        assert (cols, rows, truncated) == (["order_id"], [(10,), (11,)], True)
    finally:
        con.close()


def test_sqlite_timeout_triggers(sqlite_db: Path):
    con = connect_sqlite_readonly(sqlite_db)
    try:
        heavy = (
            "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r WHERE x < 50000000) "
            "SELECT sum(x) FROM r"
        )
        with pytest.raises(TimeoutError):
            run_query(con, heavy, timeout_s=0.1)
    finally:
        con.close()


def test_sqlite_dialect_queries_and_graph_end_to_end(sqlite_db: Path):
    allowed = frozenset({"customers", "orders"})
    sqlite_sql = (
        "SELECT c.`name`, IIF(o.amount > 80, 'high', 'low') AS tier, "
        "STRFTIME('%Y', o.created_at) AS yr "
        "FROM `Orders` o JOIN `Customers` c ON o.customer_id = c.id "
        "WHERE o.status = 'delivered' ORDER BY o.amount DESC"
    )
    cols, rows, truncated = safe_execute(sqlite_sql, allowed, db_path=sqlite_db)
    assert not truncated
    assert cols == ["name", "tier", "yr"]
    assert rows == [("Alice", "high", "2024"), ("Bob", "low", "2024")]

    # Full graph run with literal mismatch repair + evidence hint on SQLite.
    bad = """SELECT count(*) FROM "Orders" WHERE "status" = 'Delivered'"""
    good = """SELECT count(*) FROM "Orders" WHERE "status" = 'delivered'"""
    llm = Mock(intent(False), bad, good)
    graph = build_graph(llm, VARIANTS["gate"], db_path=sqlite_db)
    assert graph.dialect == "sqlite"
    res = ask(graph, "How many delivered orders?", "llm", evidence="status uses lowercase")
    assert res["status"] == "ok"
    assert res["rows"] == [[2]]
    assert res["trace"]["retries"] == 1
    assert "Stored spelling: 'delivered'" in llm.calls[2][1]
    assert "status uses lowercase" in llm.calls[1][0]
    assert "SQLite" in llm.calls[1][0]


def test_duckdb_extended_blocked_functions():
    for sql in (
        "SELECT * FROM sqlite_scan('x.db', 't')",
        "SELECT http_get('https://example.com')",
        "SELECT * FROM iceberg_scan('s3://bucket')",
    ):
        with pytest.raises(GuardrailError):
            validate(sql, frozenset(), dialect="duckdb")
