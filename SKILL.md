---
name: nl-to-sql-agent
description: Read-only analytics over local DuckDB and SQLite databases with schema inspection, ambiguity checks, sqlglot AST guardrails, and engine-level lockdown. Use when querying a database safely without modifying data or exposing local files.
---

# NL-to-SQL Agent

Safe, read-only SQL querying over local **DuckDB** (`.duckdb`) and **SQLite** (`.sqlite`, `.sqlite3`, `.db`) databases.

> Free/experimental portfolio project — always use read-only databases.  
> Source: https://github.com/narendrapatel6321/nl-to-sql-agent

## Default Workflow (Zero-LLM — No Extra API Key Needed)

When you (the host agent) are connected to a local database, run the deterministic `nl2sql` CLI directly instead of calling a nested LLM.

### 1. Inspect the Schema First

```bash
nl2sql inspect-schema --db path/to/database.sqlite --samples
```

Add `--semantic path/to/semantic_layer.yaml` if the user provides business definitions, or `--format text` for compact DDL-style output.

Check:
- Exact table and column names (preserve casing if quoted).
- Primary keys and foreign keys (avoid joining one-to-many tables before aggregating).
- Sample text literals (`'delivered'`, `'credit_card'`, `'sao paulo'`).

### 2. Check for Ambiguity Before Querying

If the question is not settled by the user or semantic definitions, ask **one** concise clarifying question before running SQL when two reasonable readings would change the answer:
- **Metric / column collision:** e.g. item price vs. payment value, row count vs. distinct entities.
- **Vague ranking / threshold:** "best", "top", "worst", "popular", "high-value" without a metric or minimum sample size.
- **Inclusion / status scope:** whether canceled, refunded, pending, or uncategorized rows belong.
- **Time window / date column:** "recent", "latest", or multiple timestamp columns.

### 3. Draft & Execute Read-Only SQL via Stdin

Always pass SQL over stdin (`--sql -`) to avoid shell-quoting bugs on multi-line queries:

```bash
nl2sql run-sql --db path/to/database.sqlite --sql - <<'SQL'
SELECT count(*) AS n
FROM orders
WHERE order_status = 'delivered'
SQL
```

Optional flags: `--dialect duckdb|sqlite`, `--max-rows N` (default `500`), `--timeout S` (default `15`).

The CLI validates every query through a `sqlglot` AST allowlist + native engine parser agreement, then executes on a locked-down read-only connection (`read_only=True` + external access disabled on DuckDB; `?mode=ro` + `PRAGMA query_only = ON` + `set_authorizer()` on SQLite).

### 4. Parse the Unified JSON Contract

Every command returns JSON with consistent keys:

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

- `status == "ok"`: Report the exact values returned; note if `truncated` is `true` (capped with `fetchmany`, not rewritten with `LIMIT`).
- `status == "failed"` with `error_type == "GuardrailError"`:
  - **Policy violations** (non-`SELECT`, forbidden function, disallowed table) must **never** be bypassed or retried as attacks.
  - **Syntax errors** may be corrected and re-run.
- **Empty result?** Re-check literal casing/spelling against `--samples` or a targeted `SELECT DISTINCT ... LIMIT 20` query before concluding zero matches.
- `status == "error"`: Check `error_type` (e.g., `FileNotFoundError`, `TimeoutError`, `OperationalError`) and report clearly.

## Optional Standalone Modes (Requires `LLM_API_KEY`)

If a user wants the built-in 5-node LangGraph pipeline (`interpret -> confirm -> generate -> guard -> execute`):

- **CLI (`ask`):**
  ```bash
  nl2sql ask --db path/to/db.sqlite --question "How many delivered orders?" [--semantic sem.yaml] [--evidence "hint"] [--no-gate] [--no-repair]
  ```
- **MCP stdio server** (install with `--extra mcp`):
  ```bash
  python src/mcp_server.py --db path/to/db.sqlite [--semantic sem.yaml] [--dialect sqlite]
  ```
  Exposes `inspect_database_schema` and `query_sql_agent` (always non-blocking; returns `status: "clarification_required"` for ambiguous prompts).
- **Streamlit demo UI** (install with `--extra gui`):
  ```bash
  streamlit run src/app.py
  ```

Configure credentials via `.env` (see `.env.example`): `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, and optional `LLM_TEMPERATURE` (leave blank for reasoning models that reject `temperature=0`), `LLM_MAX_TOKENS`.
