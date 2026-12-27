"""Offline tests for BIRD/Spider benchmark runner, caching, resume, and trace export."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from evals.run_benchmark import (
    detect_dataset_format,
    make_result_table,
    normalize_item,
    run_benchmark,
)
from src.config import LLMResponse
from src.graph import build_graph
from tests.mocks import intent


@pytest.fixture
def bench_env(tmp_path: Path) -> Path:
    db_root = tmp_path / "dbs"
    (db_root / "shop").mkdir(parents=True)
    (db_root / "hr").mkdir(parents=True)

    shop_db = db_root / "shop" / "shop.sqlite"
    con = sqlite3.connect(str(shop_db))
    con.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT, amount REAL)")
    con.executemany(
        "INSERT INTO orders VALUES (?, ?, ?)",
        [(1, "delivered", 10.0), (2, "delivered", 20.0), (3, "canceled", 5.0)],
    )
    con.commit()
    con.close()

    hr_db = db_root / "hr" / "hr.sqlite"
    con = sqlite3.connect(str(hr_db))
    con.execute("CREATE TABLE staff (id INTEGER PRIMARY KEY, dept TEXT)")
    con.executemany("INSERT INTO staff VALUES (?, ?)", [(1, "eng"), (2, "eng"), (3, "sales")])
    con.commit()
    con.close()
    return db_root


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_detect_and_normalize_bird_and_spider():
    bird = [
        {
            "question_id": 7,
            "db_id": "shop",
            "question": "Count delivered",
            "evidence": "status = 'delivered'",
            "SQL": "SELECT count(*) FROM orders WHERE status = 'delivered'",
            "difficulty": "simple",
        }
    ]
    assert detect_dataset_format(bird) == "bird"
    nb = normalize_item(bird[0], 0, "bird")
    assert nb["question_id"] == "7" and nb["evidence"] == "status = 'delivered'" and nb["difficulty"] == "simple"

    spider = [{"db_id": "hr", "question": "Count staff", "query": "SELECT count(*) FROM staff"}]
    assert detect_dataset_format(spider) == "spider"
    ns = normalize_item(spider[0], 3, "spider")
    assert ns["question_id"] == "spider_00003" and ns["evidence"] is None and ns["gold_sql"] == spider[0]["query"]


def test_result_table_truncation_flags():
    full = make_result_table(["a"], [(1,), (2,)], truncated=False)
    assert full == {"columns": ["a"], "rows": [[1], [2]], "total_rows": 2, "complete": True}

    capped = make_result_table(["a"], [(1,), (2,)], truncated=True)
    assert capped == {"columns": ["a"], "rows": [[1], [2]], "total_rows": None, "complete": False}


def test_benchmark_caching_evidence_metrics_and_export(bench_env: Path, tmp_path: Path):
    questions = [
        {
            "question_id": 1,
            "db_id": "shop",
            "question": "How many delivered orders?",
            "evidence": "delivered means status='delivered'",
            "SQL": "SELECT count(*) FROM orders WHERE status = 'delivered'",
            "difficulty": "simple",
        },
        {
            "question_id": 2,
            "db_id": "shop",
            "question": "Show top orders",
            "evidence": "",
            "SQL": "SELECT id FROM orders ORDER BY amount DESC LIMIT 1",
            "difficulty": "moderate",
        },
        {
            "question_id": 3,
            "db_id": "hr",
            "question": "How many engineers?",
            "evidence": "dept='eng'",
            "SQL": "SELECT count(*) FROM staff WHERE dept = 'eng'",
            "difficulty": "simple",
        },
        {
            "question_id": 4,
            "db_id": "hr",
            "question": "Bad gold question",
            "evidence": "",
            "SQL": "SELECT nope FROM missing_table",
            "difficulty": "challenging",
        },
    ]
    q_path = tmp_path / "bird.json"
    q_path.write_text(json.dumps(questions), encoding="utf-8")
    out_path = tmp_path / "out" / "bird_items.jsonl"

    build_calls: list[str] = []

    def tracking_builder(*args, **kwargs):
        build_calls.append(Path(kwargs["db_path"]).name)
        return build_graph(*args, **kwargs)

    prompts_seen: list[str] = []

    class FakeLLM:
        def complete(self, system: str, user: str) -> LLMResponse:
            prompts_seen.append(system)
            if system.startswith("You check"):
                return LLMResponse(intent("top orders" in user.lower()), "mock", 10, 5, 0.01)
            if "delivered" in user:
                return LLMResponse("SELECT count(*) FROM orders WHERE status = 'delivered'", "mock", 10, 5, 0.01)
            if "engineers" in user:
                return LLMResponse("SELECT count(*) FROM staff WHERE dept = 'eng'", "mock", 10, 5, 0.01)
            return LLMResponse("DROP TABLE staff", "mock", 10, 5, 0.01)

    res = run_benchmark(
        q_path,
        bench_env,
        out_path,
        FakeLLM(),
        use_evidence=True,
        gate=True,
        graph_builder=tracking_builder,
    )
    # Graph cached per db_id: 2 DBs, 4 questions.
    assert build_calls == ["shop.sqlite", "hr.sqlite"]
    # Evidence passed into prompt.
    assert any("delivered means status='delivered'" in p for p in prompts_seen)

    s = res["summary"]
    assert s["total"] == 3 and s["answered"] == 2 and s["gold_errors"] == 1
    assert s["exec_accuracy"]["rate"] == 1.0  # 2/2 answered SQL queries correct
    assert s["over_refusal_rate"] == pytest.approx(1 / 3)  # 1/3 interrupted by gate
    assert s["overall_accuracy"]["rate"] == pytest.approx(2 / 3)
    assert s["error_rate"] == 0.0
    assert "simple" in s["by_difficulty"] and "shop" in s["by_db"]

    # Exact txt2sql_evaluation LabelledItem schema check.
    exported = _read_jsonl(out_path)
    assert len(exported) == 3  # gold_error skipped from export
    first = exported[0]
    assert set(first) == {"item_id", "group_id", "split", "set", "family", "slices", "trace", "gt", "label"}
    assert first["set"] == "S5" and first["label"] == "unlabelled"
    assert first["trace"]["final_answer"] is None
    assert first["trace"]["hint"] == "delivered means status='delivered'"
    assert first["trace"]["steps"][0]["result"] == {
        "columns": ["count(*)"],
        "rows": [[2]],
        "total_rows": 1,
        "complete": True,
    }
    assert first["gt"]["sql_chain"] == [questions[0]["SQL"]]
    assert first["gt"]["results"][0]["rows"] == [[2]]


def test_benchmark_resume_retries_api_error_without_duplicates(bench_env: Path, tmp_path: Path):
    questions = [
        {"db_id": "shop", "question": "Q1", "query": "SELECT count(*) FROM orders"},
        {"db_id": "shop", "question": "Q2", "query": "SELECT count(*) FROM orders WHERE status = 'delivered'"},
    ]
    q_path = tmp_path / "spider.json"
    q_path.write_text(json.dumps(questions), encoding="utf-8")
    out_path = tmp_path / "spider_items.jsonl"

    calls = {"Q1": 0, "Q2": 0}

    class FlakyLLM:
        def complete(self, system: str, user: str) -> LLMResponse:
            calls[user] += 1
            if user == "Q2" and calls["Q2"] == 1:
                raise RuntimeError("429 rate limit")
            if user == "Q1":
                return LLMResponse("SELECT count(*) FROM orders", "mock", 5, 5, 0.01)
            return LLMResponse("SELECT count(*) FROM orders WHERE status = 'delivered'", "mock", 5, 5, 0.01)

    run1 = run_benchmark(q_path, bench_env, out_path, FlakyLLM(), gate=False)
    assert run1["summary"]["api_errors"] == 1
    assert run1["summary"]["answered"] == 1
    # api_error item must NOT be written to `--out`.
    assert [x["item_id"] for x in _read_jsonl(out_path)] == ["spider:spider_00000"]

    run2 = run_benchmark(q_path, bench_env, out_path, FlakyLLM(), gate=False, resume=True)
    # Q1 was skipped on resume; Q2 was retried and succeeded.
    assert calls["Q1"] == 1 and calls["Q2"] == 2
    assert run2["summary"]["api_errors"] == 0
    assert run2["summary"]["exec_accuracy"]["rate"] == 1.0
    ids = [x["item_id"] for x in _read_jsonl(out_path)]
    assert ids == ["spider:spider_00000", "spider:spider_00001"]
