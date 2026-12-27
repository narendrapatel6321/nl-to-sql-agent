---
name: nl-to-sql-agent
description: Use when answering analytical questions, counting rows, joining tables, or exploring local DuckDB (.duckdb) or SQLite (.sqlite, .sqlite3, .db) databases where writes, DDL, or local file reads must be blocked.
---

# NL-to-SQL Agent

Read-only SQL querying over local **DuckDB** (`.duckdb`) and **SQLite** (`.sqlite`, `.sqlite3`, `.db`) databases with AST guardrails and engine-level lockdown.

> Free/experimental MIT-licensed portfolio project — always point it at read-only databases.  
> Source: https://github.com/narendrapatel6321/nl-to-sql-agent

## Setup

Requires Python 3.11+. Check `command -v nl2sql` first; if missing, install the lean core CLI from this skill folder (no Streamlit or MCP extras required):

```bash
uv pip install -e .        # core CLI only
# or: pip install -e .
# optional extras: uv pip install -e ".[mcp]"  |  uv pip install -e ".[gui]"
```

## Quick Reference

| Task | Command | LLM Key? |
|---|---|---|
| Inspect tables, PK/FK, and sample literals | `nl2sql inspect-schema --db <path> --samples` | No |
| Run validated read-only SQL (stdin) | `nl2sql run-sql --db <path> --sql -` | No |
| Standalone 5-node LangGraph query | `nl2sql ask --db <path> --question "<q>"` | Yes |
| MCP stdio server (`--extra mcp`) | `python src/mcp_server.py --db <path>` | Yes |
| Streamlit demo UI (`--extra gui`) | `streamlit run src/app.py` | Optional |

## Default Workflow (Zero-LLM)

Use the deterministic `nl2sql` CLI directly whenever you (the host agent) write the SQL. No nested `LLM_API_KEY` is needed.

1. **Inspect the schema before writing SQL:**
   ```bash
   nl2sql inspect-schema --db path/to/database.sqlite --samples
   ```
   Add `--semantic path/to/semantic_layer.yaml` if business definitions exist, or `--format text` for compact DDL-style output.

2. **Check for ambiguity before querying** (using the schema from step 1 to ground the choices):
   Ask **one** concise clarifying question covering the missing decision(s) instead of guessing when two reasonable readings would change the answer:
   - **Metric / column collision:** item price vs. payment value, row count vs. distinct entities.
   - **Vague ranking / threshold:** "best", "top", "worst", "popular", "high-value" without a metric or minimum sample size.
   - **Status / inclusion scope:** whether canceled, refunded, pending, or null rows belong.
   - **Time window / date column:** "recent", "latest", or multiple timestamp columns.

3. **Execute read-only SQL via stdin (`--sql -`):**
   ```bash
   nl2sql run-sql --db path/to/database.sqlite --sql - <<'SQL'
   SELECT count(*) AS n
   FROM orders
   WHERE order_status = 'delivered'
   SQL
   ```
   Optional flags: `--dialect duckdb|sqlite` (only needed for non-standard file extensions; `.duckdb` and `.sqlite`/`.sqlite3`/`.db` are auto-detected), `--max-rows N` (default `500`), `--timeout S` (default `15`).

4. **Handle the unified JSON payload** (exit code `0` for `ok` / `clarification_required`, `1` for `failed` / `error`):
   Every JSON command returns these base keys (`inspect-schema` adds `tables`, `schema_text`, and `semantic_layer`, or prints plain DDL with `--format text`):
   ```json
   {
     "status": "ok",
     "dialect": "sqlite",
     "sql": "SELECT ...",
     "columns": ["n"],
     "rows": [[42]],
     "row_count": 1,
     "truncated": false,
     "error": null,
     "error_type": null
   }
   ```
   - `status == "ok"`: Report exact values; mention if `truncated` is `true` (capped with `fetchmany`, SQL is never rewritten with `LIMIT`).
   - `status == "clarification_required"` (`ask`/MCP mode): Relay `clarification.choices` to the user without guessing.
   - `status == "failed"` with `error_type == "GuardrailError"`:
     - **Policy violation** (`error` contains `Forbidden`, `Only SELECT`, `not allowed`, `Exactly one statement`, or `policy blocked`) → stop and explain. Never bypass or retry with workarounds.
     - **Syntax error** (`error` contains `SQL did not parse` or `SQL is empty`) → fix the SQL and re-run.
   - `status == "error"`: Report `error_type` (e.g., `FileNotFoundError`, `TimeoutError`, `OperationalError`) and `error`.

## Common Mistakes

| Mistake | Fix |
|---|---|
| Passing multi-line SQL inline as `--sql "..."` | Pipe via `--sql -` heredoc to avoid shell-quoting bugs. |
| Joining one-to-many tables before aggregating | Aggregate each child table per parent key in a CTE first. |
| Treating `0` rows or `[[0]]` / `[[null]]` as no match | Check casing/accents via `--samples` or `SELECT DISTINCT col FROM tbl LIMIT 20` (e.g., `'delivered'` vs. `'Delivered'`). |
| Retrying a blocked `DROP` / `ATTACH` / `read_text` query | Policy errors are non-repairable; never try alternate SQL or direct file access. |
| Leaving `LLM_TEMPERATURE=0` on reasoning models | Leave `LLM_TEMPERATURE=` blank in `.env` (standalone `ask`/MCP mode only). |

## Optional Standalone Modes (Requires `LLM_API_KEY`)

Configure credentials via `.env` (copy `.env.example`): `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, and optional `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`.

- **CLI (`ask`):** `nl2sql ask --db <path> --question "<q>" [--semantic sem.yaml] [--evidence "hint"] [--no-gate] [--no-repair]`
- **MCP stdio server:** Exposes `inspect_database_schema` and `query_sql_agent` (non-blocking; returns `status: "clarification_required"` for ambiguous questions).
