# NL-to-SQL Agent

A reusable, dataset-agnostic, read-only NL-to-SQL pipeline built with a 5-node LangGraph workflow. It checks ambiguity before writing SQL, enforces two independent read-only safety layers, and retries on SQL errors or literal mismatches. The Olist e-commerce dataset is used only to validate and benchmark the setup; nothing in `src/` is hardcoded to it. This repository is v1 (pure NL-to-SQL) of a three-repo suite: this repo handles read-only SQL, [`nl-to-python-agent`](https://github.com/narendrapatel6321/nl-to-python-agent) handles sandboxed Python and Pandas analysis, and [`data-analyst-agent`](https://github.com/narendrapatel6321/data-analyst-agent) orchestrates both over zero-LLM stdio MCP servers.

![Architecture](architecture.svg)

## Contents

- [Why Single-Shot Fails](#why-single-shot-fails)
- [How It Works (5-Node Pipeline)](#how-it-works-5-node-pipeline)
- [Two Layers of Safety](#two-layers-of-safety)
- [Evaluation Results](#evaluation-results)
- [Cross-Dataset Proof (TPC-H)](#cross-dataset-proof-tpc-h)
- [External Benchmark: BIRD Mini-Dev V2 (SQLite)](#external-benchmark-bird-mini-dev-v2-sqlite)
- [Swapping in a New Dataset](#swapping-in-a-new-dataset)
- [Quickstart](#quickstart)
- [Tech Stack](#tech-stack)
- [Repository Layout](#repository-layout)

## Why Single-Shot Fails

Single-shot LLM-to-SQL demos often fail silently on real data in three ways:

1. **Wrong totals from joins:** Joining one-to-many tables (such as order items, payments, and reviews) before grouping silently inflates sums and counts.
2. **Quiet guessing:** Words like "sales" or "best sellers" mean different things to different people; a basic prompt picks one meaning and never tells you.
3. **Simple spelling mismatches:** Filtering on `'São Paulo'` or `'Credit Card'` returns zero rows with no SQL error when the database stores `'sao paulo'` or `'credit_card'`.

This project fixes those three problems with a step-by-step pipeline.

## How It Works (5-Node Pipeline)

Implemented in `src/graph.py`, `src/nodes.py`, and `src/state.py`.

1. **`interpret` (intent and ambiguity check):** Inspects the question against the schema and optional semantic definitions to flag missing metrics, time ranges, or thresholds.
2. **`confirm` (dual-caller gate):** Separated from `interpret` so resuming a paused run does not re-call the LLM.
   - `caller_type="human"`: Pauses via LangGraph `interrupt()` and shows an "In my own words" Spec Card with options to approve, choose, edit, or cancel before any SQL runs.
   - `caller_type="llm"`: Never blocks on UI input; returns a structured `ClarificationRequired` payload so calling agents or MCP clients can handle it.
3. **`generate` (write DuckDB SQL):** Builds a read-only DuckDB query using the table schema and optional semantic YAML.
4. **`guard` (SQL safety check):** Parses the query with `sqlglot` and checks agreement with DuckDB's `extract_statements()`. Rejects anything that is not a single read-only `SELECT` or `WITH` statement. Policy violations are never retried.
5. **`execute` (run and repair):** Executes the query on a locked-down read-only DuckDB connection (capped at 500 rows). If it hits a SQL error or an empty-result literal mismatch, it feeds the exact error back to `generate` and retries up to 3 times.

## Two Layers of Safety

### Layer 1: SQL AST Check (`src/guardrail.py`)

- Allows only a single `SELECT` or `WITH` statement.
- Blocks DDL, DML, `ATTACH`, `COPY`, `EXPORT`, `PRAGMA`, and file-reading or environment functions (such as `read_text`).
- Restricts queries to a dynamic table allowlist queried directly from the active database catalog (`list_tables()`).
- Requires parser agreement between `sqlglot` and DuckDB's `extract_statements()`.

### Layer 2: DuckDB Engine Lockdown (`src/db.py`)

- Opens DuckDB with `read_only=True`.
- Disables external file access (`enable_external_access=false`) and extensions (`autoload_known_extensions=false`, `autoinstall_known_extensions=false`, `allow_community_extensions=false`).
- Applies memory, thread, and isolated per-process `0700` temporary directory limits, plus a best-effort timer interrupt.
- Applies `lock_configuration=true` last.
- Enforces the 500-row cap in Python via `fetchmany(500)` rather than mutating SQL strings.

### Zero-LLM Attack Verification (`demo.run_attacks()`)

Both attack queries are blocked independently by Layer 1 and Layer 2:

```sql
SELECT content FROM read_text('.env');
DROP TABLE some_table;
```

## Evaluation Results

Four variants were tested sequentially on the same frozen Olist test split (N = 40 questions, 7 buckets), with `api_errors: 0` on all four runs. Model used: `gemini-3.5-flash-lite`, paced at 7.5 seconds between questions to stay under a 15 RPM free-tier limit.

| Variant | What it adds |
|---|---|
| `baseline` | Table schema only, one shot |
| `semantic` | Business definitions and data notes (`data/semantic_layer.yaml`) |
| `repair` | Bounded retry loop (up to 3 tries) for SQL errors and spelling mismatches |
| `gate` | Upfront ambiguity check |

### Ablation Results

| Metric | `baseline` | `semantic` | `repair` | **`gate`** |
|---|---|---|---|---|
| Clear Accuracy (n=31) | 58.1% (18/31) | 93.5% (29/31) | 93.5% (29/31) | **93.5% (29/31)** |
| Clear Accuracy, 95% Wilson CI | [40.8%, 73.6%] | [79.3%, 98.2%] | [79.3%, 98.2%] | **[79.3%, 98.2%]** |
| Task Success (n=40) | 45.0% (18/40) | 72.5% (29/40) | 72.5% (29/40) | **85.0% (34/40)** |
| Task Success, 95% Wilson CI | [30.7%, 60.2%] | [57.2%, 83.9%] | [57.2%, 83.9%] | **[70.9%, 92.9%]** |
| Silent Wrong Rate | 35.0% | 7.5% | 10.0% | **5.0%** |
| Exec Error Rate | 2.5% | 0.0% | 0.0% | **0.0%** |
| Gate Precision / Recall | N/A | N/A | N/A | **1.00 / 0.56** |
| Mean Retries | 0.00 | 0.00 | 0.00 | **0.00** |
| Median / p95 Latency | 1.20s / 3.82s | 0.97s / 4.78s | 2.68s / 5.25s | **3.92s / 9.81s** |
| Mean Tokens | 533 | 1,077 | 1,078 | **2,478** |

> `gate` has the highest task success and lowest silent wrong rate, at a higher token and latency cost. It caught 5/9 ambiguous prompts with 0 false positives (0.0% unnecessary interrupt rate).

### Per-Bucket Task Success

| Bucket | `baseline` | `semantic` | `repair` | `gate` |
|---|---|---|---|---|
| `clear_single` | 7/7 | 7/7 | 7/7 | 7/7 |
| `clear_join` | 1/8 | 6/8 | 6/8 | 6/8 |
| `grain` | 6/7 | 7/7 | 7/7 | 7/7 |
| `ambiguous` | 0/9 | 0/9 | 0/9 | 5/9 |
| `looks_ambiguous` | 0/4 | 4/4 | 4/4 | 4/4 |
| `empty` | 3/3 | 3/3 | 3/3 | 3/3 |
| `literal` | 1/2 | 2/2 | 2/2 | 2/2 |

### Key Takeaways

- **The semantic layer drove the biggest improvement.** Clear accuracy jumped +35.4 points (58.1% to 93.5%), silent wrong answers fell from 35.0% to 7.5%, and execution errors dropped to 0.0%. Most of that lift came from `clear_join` (1/8 to 6/8) and `looks_ambiguous` (0/4 to 4/4).
- **The repair loop stayed idle on the test split** (`mean_retries: 0.00`) because `semantic` already hit 0.0% execution errors and 2/2 on `literal`. The slight silent-wrong shift from 7.5% to 10.0% between `semantic` and `repair` is normal LLM sampling variance. In the fault-injection demo (`'Delivered'` instead of `'delivered'`), the repair loop caught the empty result and fixed it in 1 retry.
- **The intent gate traded speed and tokens for safety.** It caught 5/9 ambiguous prompts with 0 false positives, lifting overall task success from 72.5% to 85.0% and cutting silent wrong answers to 5.0%, at roughly 2.3x mean tokens (2,478 vs 1,077) and about 4x median latency (3.92s vs 0.97s; p95 9.81s).

### Honest Limits

- Olist has only 9 clean tables, so this benchmark does not test schema linking inside a 50-table warehouse.
- The test split has 40 questions (and smaller counts per bucket), so a single flipped answer moves a bucket score noticeably and Wilson 95% confidence intervals are wide.
- Free-tier API rate limits require pacing requests (7.5 seconds apart for a 15 RPM cap) to finish cleanly without 429 errors.

## Cross-Dataset Proof (TPC-H)

To verify nothing in `src/` depends on Olist, the notebook generates a real TPC-H database (8 tables, scale factor 0.01) using DuckDB's built-in generator and runs the exact same pipeline with no semantic YAML and no code changes.

- The guardrail dynamically switched its allowed table list to the 8 TPC-H tables (`customer`, `lineitem`, `nation`, `orders`, `part`, `partsupp`, `region`, `supplier`) and blocked an Olist-only table (`order_items`).
- Across 8 varied test prompts (single aggregation, top-5 join, regional revenue sum, date filter, `HAVING`/`GROUP BY`, segment average, window rank, and one ambiguous prompt), all 7 clear queries returned status `ok` with 0 retries, and the ambiguous prompt ("Show the best suppliers.") returned `clarification_required`.

## External Benchmark: BIRD Mini-Dev V2 (SQLite)

Olist proved the semantic layer and ambiguity gate on 9 clean DuckDB tables, and TPC-H proved nothing in `src/` was tied to Olist. What neither tested was **messy, unfamiliar SQLite schemas**—or whether the repair loop actually earns its keep when the model hits real-world friction.

To find out, the same pipeline (with no dataset-specific semantic YAML, using `gemini-3.5-flash-lite` in `--no-gate --evidence` mode paced at 7.5s) ran against **BIRD Mini-Dev V2** (11 SQLite databases, 498 unique question IDs; 496 scored after 2 gold queries hit the 15s SQLite timeout).

### Headline Results

| Metric | BIRD Mini-Dev V2 (`no-gate + evidence`) |
|---|---|
| Strict Execution Accuracy | **58.3% (289/496)** |
| 95% Wilson CI | **[53.9%, 62.5%]** |
| Execution Error Rate | **0.0% (0/496)** |
| API Errors / Gold Timeouts | `0` / `2` (`bird:518`, `bird:701` at 15.0s) |
| Mean Retries | **0.06** (29 repaired queries) |
| Mean Tokens | **745** |
| Median / p95 Latency | **1.12s / 5.96s** |

### By Difficulty

| Difficulty | Correct / Total | Strict Exec Accuracy |
|---|---|---|
| `simple` | 106 / 148 | **71.6%** |
| `moderate` | 137 / 247 | **55.5%** |
| `challenging` | 46 / 101 | **45.5%** |

Across individual databases, accuracy ranged from **42.0%** (`thrombosis_prediction`, 21/50) and **45.0%** (`toxicology`, 18/40) up to **72.9%** (`student_club`, 35/48) and **84.6%** (`superhero`, 44/52).

### Where the Repair Loop Finally Paid Off

On the clean Olist test split, the retry loop never fired (`mean_retries: 0.00`). On unfamiliar BIRD SQLite schemas, it fired on **29 queries**, recovered **all 29** to valid executable SQL (keeping the final execution error rate at **0.0%**), and flipped **12 of those 29 into exact gold matches**—a **+2.4 point lift** (`277/496 = 55.8%` → `289/496 = 58.3%`). The 2 gold timeouts also confirmed SQLite's `set_progress_handler()` timeout cuts off runaway queries cleanly.

### What the 207 Misses Tell Us

Every single miss was `wrong_result`—no guardrail false positives, syntax crashes, or timeouts. Classifying predicted vs. gold result tables explains why:

| Miss Category | Count (% of Misses) | % of All 496 | What It Points To |
|---|---:|---:|---|
| `same_shape_wrong_values` | 95 (45.9%) | 19.2% | Filter, join, or encoded-value logic |
| `wrong_row_count` | 46 (22.2%) | 9.3% | Join cardinality, `DISTINCT`, or scope |
| `wrong_col_count` | 39 (18.8%) | 7.9% | Strict-EX mismatch (16 extra-col, 10 with matching row counts; 23 fewer-col) |
| `empty_pred_vs_nonempty_gold` | 27 (13.0%) | 5.4% | Literal, casing, or date-format mismatch |

**Takeaway for the broader three-repo plan:** **68.1% (141/207)** of misses are reasoning/join/value-encoding errors (`same_shape_wrong_values` + `wrong_row_count`), not SQL syntax failures—and **18.8%** are column-count mismatches under strict execution matching. Rather than overfitting prompts in this standalone single-shot tool, the highest-leverage next step belongs in the **third orchestrator repo**: letting an agent inspect sample literals and run 1–2 exploratory read-only SQL probes before drafting the final query. All 496 runs are exported as `LabelledItem` JSONL (`set="S5"`, `final_answer=None`) so they can plug straight into [`txt2sql_evaluation`](https://github.com/rmartinshort/txt2sql_evaluation) for hybrid grading alongside those orchestrator traces.

## Swapping in a New Dataset

To run this agent on another DuckDB or SQLite dataset, provide:

| Input | Required | How to pass it |
|---|---|---|
| DuckDB or SQLite database path | Yes | `--db` in CLI/evals, or `db_path` in `build_graph()` |
| Semantic definitions YAML | No (pass `None` for schema-only mode) | `--semantic` in CLI/evals, or `semantic_path` in `build_graph()` |
| Evaluation questions JSON | No | `--questions` in evals (`evals.run_benchmark` accepts BIRD/Spider JSON) |

## Quickstart

### Google Colab (recommended for the notebook)

Google Colab (Ubuntu Linux) is the recommended runner for `nl-to-sql-agent.ipynb` and avoids native cryptography/OpenSSL build issues on Intel Macs. Store `LLM_API_KEY` in Colab Secrets.

Run `uv sync --frozen` to populate `.venv`, then add `.venv/lib/python*/site-packages` to `sys.path` before importing `src` in Python notebook cells (or use `uv run` for shell commands).

### Local Linux with `uv`

1. Install dependencies from the lockfile:

```bash
uv sync --frozen
```

2. Build the reference Olist DuckDB database (pinned CSV commit, locked definitions: revenue 13,221,498.11, late orders 6,534):

```bash
uv run python data/load_olist.py
```

3. Run offline tests:

```bash
uv run pytest -q
```

4. Configure environment variables (copy `.env.example` to `.env`):

```bash
cp .env.example .env
```

`LLM_BASE_URL` is an OpenAI-compatible endpoint. Example values:

```text
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_API_KEY=
LLM_MODEL=gemini-3.5-flash-lite
```

5. Run the 4-step ablation. Run dev first before `--split test`, and use `--delay` to pace free-tier RPM limits:

```bash
uv run python -m evals.run_ablation --variant baseline --split test --delay 7.5
uv run python -m evals.run_ablation --variant semantic --split test --delay 7.5
uv run python -m evals.run_ablation --variant repair --split test --delay 7.5
uv run python -m evals.run_ablation --variant gate --split test --delay 7.5
```

6. Dual-mode CLI (`nl2sql`), optional interfaces, and agent skill:

```bash
# Zero-LLM mode (no API key needed; works on DuckDB or SQLite)
uv run nl2sql inspect-schema --db data/olist.duckdb --samples
uv run nl2sql run-sql --db data/olist.duckdb --sql - <<< "SELECT count(*) FROM orders"

# Full LangGraph mode
uv run nl2sql ask --db data/olist.duckdb --question "How many delivered orders?" --semantic data/semantic_layer.yaml

# BIRD / Spider benchmark runner (+ txt2sql_evaluation JSONL export)
uv run python -m evals.run_benchmark --questions path/to/mini_dev_sqlite.json --db-root path/to/dev_databases --out evals/results/bird_items.jsonl --evidence

# Optional Streamlit UI (--extra gui)
uv run --extra gui streamlit run src/app.py

# Optional MCP stdio server (--extra mcp; --no-llm hides query_sql_agent & skips .env)
uv run --extra mcp python -m src.mcp_server --db data/olist.duckdb --semantic data/semantic_layer.yaml
uv run --extra mcp python -m src.mcp_server --no-llm --db data/olist.duckdb --export-root /path/to/staging
```

See [SKILL.md](SKILL.md) for using this repository directly as an agent skill (zero-LLM default for Claude Code, Codex, and Cursor).

## Tech Stack

Python 3.11+, `uv`, LangGraph, DuckDB, `sqlglot`, Pydantic v2, `pydantic-settings`, OpenAI-compatible client SDK, PyYAML, Streamlit, official `mcp` Python SDK, `pytest`.

## Repository Layout

| Path | Purpose |
|---|---|
| `src/config.py` | Settings and OpenAI-compatible LLM client wrapper (optional `temperature` / `max_tokens`) |
| `src/db.py` | Read-only DuckDB and SQLite engines, FK/PK + sample introspection, and timeouts |
| `src/cli.py` | Dual-mode `nl2sql` CLI (`inspect-schema`, `run-sql`, `ask`) with unified JSON payloads |
| `src/guardrail.py` | Dialect-aware `sqlglot` AST allowlist, forbidden function/node checks, and engine parser agreement |
| `src/prompts.py` | System and node prompts with optional semantic YAML injection |
| `src/state.py` | LangGraph `AgentState` schema |
| `src/nodes.py` | Five pipeline nodes (`interpret`, `confirm`, `generate`, `guard`, `execute`) and variant configs |
| `src/graph.py` | Compiled LangGraph `StateGraph` with `ask()` and `resume()` helpers |
| `src/demo.py` | Zero-LLM attack runner, fault-injection LLM wrapper, and demo fixtures |
| `src/app.py` | Streamlit UI |
| `src/mcp_server.py` | Stdio MCP server (`inspect_database_schema(samples=...)`, `run_sql`, `export_sql_to_parquet`, optional `query_sql_agent`; `--no-llm` and `--export-root` flags) |
| `data/load_olist.py` | Downloads pinned Olist CSVs, verifies row counts and data traps, and builds `data/olist.duckdb` |
| `data/semantic_layer.yaml` | Business metric definitions, as-of date rules, and data notes for Olist |
| `evals/questions.json` | Stratified 60-question Olist evaluation set (20 dev / 40 frozen test) |
| `evals/scorer.py` | Frozen result-set scorer and Wilson 95% confidence interval calculation |
| `evals/run_baseline.py` | Single-prompt baseline runner |
| `evals/run_ablation.py` | Paced ablation runner supporting `--variant`, `--split`, `--semantic`, `--db`, `--dialect`, `--questions`, and `--delay` |
| `evals/run_benchmark.py` | BIRD / Spider runner with per-`db_id` caching, resume support, and `txt2sql_evaluation` JSONL export |
| `SKILL.md` | Agent skill guide (zero-LLM default workflow for Claude Code, Codex, Cursor) |
| `tests/` | Unit, graph, CLI, benchmark, security, MCP, app, and eval tests |
| `architecture.svg` | 5-node pipeline diagram |
| `pyproject.toml`, `uv.lock` | Project metadata, optional extras (`gui`, `mcp`, `eval`), and locked dependencies |
