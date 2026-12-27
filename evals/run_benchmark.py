"""BIRD / Spider benchmark runner with resume support and `txt2sql_evaluation` JSONL export.

  uv run python -m evals.run_benchmark \
    --questions data/bird_mini_dev/mini_dev_sqlite.json \
    --db-root data/bird_mini_dev/dev_databases \
    --out evals/results/bird_items.jsonl \
    --evidence --no-gate --delay 4.0

Outputs:
  <out>               Pure `txt2sql_evaluation` LabelledItem JSONL (no api_error / duplicate rows)
  <out>.eval.jsonl    Per-item eval verdicts (used for resume; api_error items are retried)
  <out>.summary.json  Aggregate metrics separating exec_accuracy, over_refusal_rate, and errors
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals.run_baseline import execute
from evals.scorer import results_match, wilson
from src.config import LLMClient, OpenAICompatibleClient
from src.graph import ask, build_graph
from src.nodes import Variant, _plain

EVAL_MAX_ROWS = 100_000


def detect_dataset_format(raw_items: list[dict[str, Any]], fmt: str = "auto") -> str:
    if fmt in ("bird", "spider"):
        return fmt
    if not raw_items:
        raise ValueError("Cannot auto-detect format for empty question list; pass --format.")
    sample = raw_items[0]
    if "SQL" in sample or "question_id" in sample:
        return "bird"
    if "query" in sample:
        return "spider"
    raise ValueError(f"Unrecognized dataset keys: {sorted(sample.keys())}")


def normalize_item(raw: dict[str, Any], index: int, fmt: str) -> dict[str, Any]:
    if fmt == "bird":
        qid = str(raw.get("question_id", f"bird_{index:05d}"))
        evidence = raw.get("evidence")
        evidence = str(evidence).strip() if evidence else None
        return {
            "question_id": qid,
            "dataset": "bird",
            "db_id": str(raw["db_id"]),
            "question": str(raw["question"]),
            "evidence": evidence or None,
            "gold_sql": str(raw["SQL"]),
            "difficulty": str(raw.get("difficulty") or "unknown"),
        }
    if fmt == "spider":
        return {
            "question_id": f"spider_{index:05d}",
            "dataset": "spider",
            "db_id": str(raw["db_id"]),
            "question": str(raw["question"]),
            "evidence": None,
            "gold_sql": str(raw["query"]),
            "difficulty": str(raw.get("difficulty") or "unknown"),
        }
    raise ValueError(f"Unsupported format: {fmt!r}")


def resolve_db_path(db_root: Path, db_id: str) -> Path:
    nested = db_root / db_id / f"{db_id}.sqlite"
    if nested.exists():
        return nested
    flat = db_root / f"{db_id}.sqlite"
    if flat.exists():
        return flat
    raise FileNotFoundError(f"SQLite DB for db_id={db_id!r} not found under {db_root}")


def compute_group_id(db_id: str, question: str) -> str:
    raw = f"{db_id.strip().lower()}::{question.strip().lower()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_result_table(columns: list[str], rows: list[tuple] | list[list], truncated: bool) -> dict[str, Any]:
    plain_rows = [[_plain(v) for v in row] for row in rows]
    return {
        "columns": list(columns),
        "rows": plain_rows,
        "total_rows": len(plain_rows) if not truncated else None,
        "complete": not truncated,
    }


def build_labelled_item(
    item: dict[str, Any],
    *,
    split: str,
    family: str,
    db_sha256: str,
    use_evidence: bool,
    res: dict[str, Any],
    pred_table: dict[str, Any] | None,
    gold_table: dict[str, Any] | None,
) -> dict[str, Any]:
    item_id = f"{item['dataset']}:{item['question_id']}"
    group_id = compute_group_id(item["db_id"], item["question"])
    attempts = (res.get("trace") or {}).get("attempts") or []
    steps: list[dict[str, Any]] = []
    if attempts:
        last_idx = len(attempts) - 1
        for i, att in enumerate(attempts):
            is_final_ok = i == last_idx and att.get("error") is None and pred_table is not None
            steps.append({
                "index": i + 1,
                "sql": att.get("sql") or "",
                "result": pred_table if is_final_ok else None,
            })
    elif res.get("sql") is not None:
        steps.append({
            "index": 1,
            "sql": res["sql"],
            "result": pred_table,
        })

    return {
        "item_id": item_id,
        "group_id": group_id,
        "split": split,
        "set": "S5",
        "family": family,
        "slices": [item["difficulty"]] if item.get("difficulty") else [],
        "trace": {
            "trace_id": item_id,
            "group_id": group_id,
            "question": item["question"],
            "hint": item["evidence"] if use_evidence else None,
            "db_id": item["db_id"],
            "db_sha256": db_sha256,
            "steps": steps,
            "final_answer": None,  # sql_only mode; orchestrator sets prose for full_trace
        },
        "gt": {
            "item_ref": f"{item_id}:gt",
            "sql_chain": [item["gold_sql"]],
            "results": [gold_table] if gold_table is not None else [],
        },
        "label": "unlabelled",
    }


def _rate_block(k: int, n: int) -> dict[str, Any]:
    return {
        "k": k,
        "n": n,
        "rate": k / n if n else None,
        "wilson_95": list(wilson(k, n)),
    }


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    api_errors = sum(r["status"] == "api_error" for r in records)
    gold_errors = sum(r["status"] == "gold_error" for r in records)
    scored = [r for r in records if r["status"] not in ("api_error", "gold_error")]
    answered = [r for r in scored if r["status"] == "executed"]
    n_scored = len(scored)
    n_answered = len(answered)
    n_correct = sum(r["correct"] for r in answered)
    n_interrupted = sum(r["interrupted"] for r in scored)
    n_exec_error = sum(r["status"] == "exec_error" for r in scored)

    lat = sorted(r["latency_s"] for r in scored if r.get("latency_s") is not None)
    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_db: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored:
        by_diff[r.get("difficulty") or "unknown"].append(r)
        by_db[r["db_id"]].append(r)

    def slice_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ans = [x for x in rows if x["status"] == "executed"]
        return {
            "n": len(rows),
            "answered": len(ans),
            "correct": sum(x["correct"] for x in ans),
            "exec_accuracy": sum(x["correct"] for x in ans) / len(ans) if ans else None,
            "over_refusal_rate": sum(x["interrupted"] for x in rows) / len(rows) if rows else None,
        }

    return {
        "total": n_scored,
        "answered": n_answered,
        "exec_accuracy": _rate_block(n_correct, n_answered),
        "overall_accuracy": _rate_block(n_correct, n_scored),
        "over_refusal_rate": n_interrupted / n_scored if n_scored else None,
        "error_rate": n_exec_error / n_scored if n_scored else None,
        "api_errors": api_errors,
        "gold_errors": gold_errors,
        "mean_retries": statistics.mean(r.get("retries") or 0 for r in scored) if n_scored else None,
        "mean_tokens": statistics.mean(r.get("tokens") or 0 for r in scored) if n_scored else None,
        "latency_p50_s": statistics.median(lat) if lat else None,
        "latency_p95_s": lat[max(0, -(-95 * len(lat) // 100) - 1)] if lat else None,
        "by_difficulty": {k: slice_stats(v) for k, v in sorted(by_diff.items())},
        "by_db": {k: slice_stats(v) for k, v in sorted(by_db.items())},
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_benchmark(
    questions_path: Path,
    db_root: Path,
    out_path: Path,
    llm: LLMClient,
    *,
    fmt: str = "auto",
    use_evidence: bool = False,
    gate: bool = True,
    repair: bool = True,
    semantic_dir: Path | None = None,
    limit: int | None = None,
    delay_s: float = 0.0,
    split: str = "dev",
    family: str = "nl-to-sql-agent",
    max_rows: int = EVAL_MAX_ROWS,
    resume: bool = True,
    graph_builder=build_graph,
) -> dict[str, Any]:
    raw_items = json.loads(questions_path.read_text(encoding="utf-8"))
    resolved_fmt = detect_dataset_format(raw_items, fmt)
    items = [normalize_item(r, i, resolved_fmt) for i, r in enumerate(raw_items)]
    if limit is not None:
        items = items[:limit]

    eval_path = out_path.with_name(out_path.name + ".eval.jsonl")
    summary_path = out_path.with_name(out_path.name + ".summary.json")

    if not resume:
        out_path.unlink(missing_ok=True)
        eval_path.unlink(missing_ok=True)

    # Keep latest non-api_error verdict per question_id when resuming.
    records_by_id: dict[str, dict[str, Any]] = {}
    if resume:
        for rec in _load_jsonl(eval_path):
            if rec.get("status") != "api_error":
                records_by_id[str(rec["question_id"])] = rec

    exported_ids: set[str] = set()
    if resume:
        for exp_item in _load_jsonl(out_path):
            exported_ids.add(str(exp_item["item_id"]))

    cache: dict[str, tuple[Any, Path, str]] = {}

    def get_graph(db_id: str):
        if db_id not in cache:
            db_path = resolve_db_path(db_root, db_id)
            sem_path = None
            if semantic_dir is not None:
                candidate = semantic_dir / f"{db_id}.yaml"
                if candidate.exists():
                    sem_path = candidate
            variant = Variant(semantic=sem_path is not None, repair=repair, gate=gate)
            graph = graph_builder(
                llm, variant=variant, db_path=db_path, semantic_path=sem_path, dialect="sqlite"
            )
            cache[db_id] = (graph, db_path, file_sha256(db_path))
        return cache[db_id]

    for i, item in enumerate(items, 1):
        qid = item["question_id"]
        if resume and qid in records_by_id:
            continue

        item_id = f"{item['dataset']}:{qid}"
        base_rec: dict[str, Any] = {
            "question_id": qid,
            "db_id": item["db_id"],
            "difficulty": item["difficulty"],
            "correct": False,
            "interrupted": False,
            "retries": 0,
            "tokens": 0,
            "latency_s": None,
            "sql": None,
            "error": None,
            "error_type": None,
        }
        try:
            graph, db_path, db_sha = get_graph(item["db_id"])
        except Exception as exc:
            rec = base_rec | {
                "status": "gold_error",
                "error": str(exc)[:300],
                "error_type": type(exc).__name__,
            }
            records_by_id[qid] = rec
            _append_jsonl(eval_path, rec)
            continue

        hint = item["evidence"] if use_evidence else None
        t0 = time.perf_counter()
        try:
            res = ask(graph, item["question"], "llm", evidence=hint)
        except Exception as exc:
            rec = base_rec | {
                "status": "api_error",
                "latency_s": time.perf_counter() - t0,
                "error": str(exc)[:300],
                "error_type": type(exc).__name__,
            }
            records_by_id[qid] = rec
            _append_jsonl(eval_path, rec)
            # Do NOT write api_error items to `--out` so retries never create duplicates.
            continue

        trace = res.get("trace") or {}
        rec = base_rec | {
            "latency_s": time.perf_counter() - t0,
            "retries": trace.get("retries") or 0,
            "tokens": (trace.get("prompt_tokens") or 0) + (trace.get("completion_tokens") or 0),
            "sql": res.get("sql"),
            "error": res.get("error"),
            "error_type": res.get("error_type"),
        }

        pred_table: dict[str, Any] | None = None
        gold_table: dict[str, Any] | None = None
        try:
            g_cols, g_rows, g_trunc = execute(
                item["gold_sql"], db_path=db_path, dialect="sqlite", max_rows=max_rows
            )
            gold_table = make_result_table(g_cols, g_rows, g_trunc)
        except Exception as exc:
            rec |= {
                "status": "gold_error",
                "error": str(exc)[:300],
                "error_type": type(exc).__name__,
            }
            records_by_id[qid] = rec
            _append_jsonl(eval_path, rec)
            continue

        if res["status"] == "clarification_required":
            rec |= {"status": "clarification", "interrupted": True}
        elif res["status"] == "failed":
            rec |= {"status": "exec_error"}
        else:
            try:
                p_cols, p_rows, p_trunc = execute(
                    res["sql"], db_path=db_path, dialect="sqlite", max_rows=max_rows
                )
                pred_table = make_result_table(p_cols, p_rows, p_trunc)
                rec["correct"] = (
                    not p_trunc
                    and not g_trunc
                    and results_match(g_rows, p_rows, len(g_cols), len(p_cols), ordered=False)
                )
                rec["status"] = "executed"
            except Exception as exc:
                rec |= {
                    "status": "exec_error",
                    "error": str(exc)[:300],
                    "error_type": type(exc).__name__,
                }

        records_by_id[qid] = rec
        _append_jsonl(eval_path, rec)
        if item_id not in exported_ids:
            labelled = build_labelled_item(
                item,
                split=split,
                family=family,
                db_sha256=db_sha,
                use_evidence=use_evidence,
                res=res,
                pred_table=pred_table,
                gold_table=gold_table,
            )
            _append_jsonl(out_path, labelled)
            exported_ids.add(item_id)

        if delay_s > 0 and i < len(items):
            time.sleep(delay_s)

    summary = summarise(list(records_by_id.values()))
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "format": resolved_fmt,
        "out": str(out_path),
        "eval_path": str(eval_path),
        "summary_path": str(summary_path),
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run BIRD/Spider benchmarks and export txt2sql_evaluation JSONL.")
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--db-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--format", choices=["auto", "bird", "spider"], default="auto")
    ap.add_argument("--evidence", action="store_true", help="Include BIRD evidence hints in prompt and trace.")
    ap.add_argument("--no-gate", action="store_true", help="Disable the upfront ambiguity gate.")
    ap.add_argument("--no-repair", action="store_true", help="Disable SQL retry/repair loop.")
    ap.add_argument("--semantic-dir", type=Path, default=None, help="Optional dir with <db_id>.yaml files.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--family", default="nl-to-sql-agent")
    ap.add_argument("--max-rows", type=int, default=EVAL_MAX_ROWS)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    result = run_benchmark(
        args.questions,
        args.db_root,
        args.out,
        OpenAICompatibleClient(),
        fmt=args.format,
        use_evidence=args.evidence,
        gate=not args.no_gate,
        repair=not args.no_repair,
        semantic_dir=args.semantic_dir,
        limit=args.limit,
        delay_s=args.delay,
        split=args.split,
        family=args.family,
        max_rows=args.max_rows,
        resume=not args.no_resume,
    )
    print(json.dumps(result["summary"], indent=2))
    print(f"exported {result['out']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
