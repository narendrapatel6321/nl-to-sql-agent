"""Graph nodes and the deterministic helpers they use."""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from langgraph.types import interrupt
from pydantic import ValidationError
from sqlglot import exp

from src.config import LLMClient, get_settings
from src.db import (
    Dialect,
    _is_text_type,
    connect_readonly,
    connect_sqlite_readonly,
    detect_dialect,
    format_schema,
    inspect_schema,
    quote_ident,
    run_query,
)
from src.guardrail import GuardrailError, execute_validated, validate
from src.prompts import build_context, extract_sql, system_prompt
from src.state import AgentState, ClarificationRequired, IntentInterpretation

MAX_RETRIES = 3
MIN_CONFIDENCE = 0.5  # self-reported and uncalibrated, so only a weak backstop
MAX_DISTINCT_SCAN = 10_000
LITERAL_SCAN_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class Variant:
    semantic: bool = False
    repair: bool = False
    gate: bool = False


VARIANTS = {  # cumulative: each adds one component to the previous
    "baseline": Variant(),
    "semantic": Variant(semantic=True),
    "repair": Variant(semantic=True, repair=True),
    "gate": Variant(semantic=True, repair=True, gate=True),
}


RULES: list[tuple[str, str, str | None, list[str]]] = []


def rule_hits(
    question: str, rules: list[tuple[str, str, str | None, list[str]]]
) -> list[tuple[str, list[str]]]:
    q = question.lower()
    return [
        (reason, choices)
        for reason, trigger, unless, choices in rules
        if re.search(trigger, q) and not (unless and re.search(unless, q))
    ]


GATE_PROMPT = """You check whether a data question can be answered without asking the user.
A term explicitly settled by the business definitions below is NOT ambiguous.
Otherwise, set needs_confirmation to true whenever a careful analyst would ask one quick
clarifying question before writing SQL because two reasonable readings would give
materially different results. Check specifically for:
- Metric or column collision: a term could map to more than one column or formula
  (e.g., item price vs. payment value, row count vs. distinct orders/customers).
- Ranking or vague threshold: words like "best", "top", "worst", "popular", "high-value",
  or "underperforming" without an explicit metric, tie-breaker, or minimum sample size.
- Inclusion / status scope: whether canceled, refunded, pending, or uncategorized rows
  belong in the result when the question does not say.
- Time window or date column: vague windows like "recent", "latest", or "trend", or
  multiple timestamp columns when the question does not specify which one.

Do NOT silently pick a default for any of the above—set needs_confirmation to true and
state your proposed default inside paraphrased_spec and assumptions_made.
Set needs_confirmation to false only when the metric, scope, ranking rule, and date
reference are all explicit or settled by the business definitions below (or the query is
a literal lookup).

Reply with one JSON object and nothing else, with these keys:
confidence (0 to 1), needs_confirmation (boolean), paraphrased_spec (string),
assumptions_made (list of strings), clarifying_choices (list of strings or null),
resolved_query (string: the question restated precisely, keeping the requested output columns).

{context}"""


def parse_interpretation(text: str) -> IntentInterpretation | None:
    candidates: list[str] = []
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S | re.I)
    if fence:
        candidates.append(fence.group(1).strip())
    candidates.append(text)

    decoder = json.JSONDecoder()
    for candidate in candidates:
        pos = 0
        while True:
            idx = candidate.find("{", pos)
            if idx < 0:
                break
            try:
                obj, end = decoder.raw_decode(candidate, idx)
            except json.JSONDecodeError:
                pos = idx + 1
                continue
            if isinstance(obj, dict):
                try:
                    return IntentInterpretation.model_validate(obj)
                except ValidationError:
                    pass
            pos = end
    return None


# ------------------------------------------------------- literal/case mismatch
def _fold(value: str) -> str:
    text = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return "".join(w for w in re.split(r"[^a-z0-9]+", text.lower()) if w != "and")


def literal_mismatches(
    tree: exp.Expression,
    db_path: Path | None,
    allowed_tables: frozenset[str],
    dialect: Dialect = "duckdb",
    schema_info: dict | None = None,
) -> list[str]:
    """Find `column = 'x'` / `column IN (...)` where 'x' is not a stored value but a
    differently written version of it is. No such evidence means no repair."""
    pairs: list[tuple[exp.Column, str]] = []
    for node in tree.find_all(exp.EQ, exp.In):
        if node.find_ancestor(exp.Not):
            continue
        if isinstance(node, exp.EQ):
            sides = (node.this, node.expression)
            col = next((s for s in sides if isinstance(s, exp.Column)), None)
            values = [s for s in sides if isinstance(s, exp.Literal)]
        else:
            col = node.this if isinstance(node.this, exp.Column) else None
            values = [v for v in node.expressions if isinstance(v, exp.Literal)]
        if col is not None:
            pairs += [(col, v.this) for v in values if v.is_string]
    if not pairs:
        return []

    info = schema_info if schema_info is not None else inspect_schema(db_path, dialect=dialect)
    # Preserve real catalog casing while matching SQL identifiers case-insensitively.
    catalog_cols: dict[tuple[str, str], tuple[str, str, str]] = {}
    for t in info["tables"]:
        for c in t["columns"]:
            catalog_cols[(t["name"].lower(), c["name"].lower())] = (t["name"], c["name"], c["type"])

    tables = [t for t in tree.find_all(exp.Table) if t.name.lower() in allowed_tables]
    aliases = {t.alias_or_name.lower(): t.name.lower() for t in tables}
    hints: list[str] = []
    timeout_s = min(get_settings().query_timeout_s, LITERAL_SCAN_TIMEOUT_S)
    con = connect_sqlite_readonly(db_path) if dialect == "sqlite" else connect_readonly(db_path)
    try:
        cache: dict[tuple[str, str], set[str] | None] = {}
        for col, literal in pairs:
            col_key, qualifier = col.name.lower(), col.table.lower()
            candidates = (
                [aliases[qualifier]] if qualifier in aliases else sorted(set(aliases.values()))
            )
            stored: set[str] = set()
            for table_key in candidates:
                meta = catalog_cols.get((table_key, col_key))
                if meta is None:
                    continue
                real_table, real_col, col_type = meta
                if not _is_text_type(col_type, dialect):
                    continue
                if (table_key, col_key) not in cache:
                    sql = f"SELECT DISTINCT {quote_ident(real_col)} FROM {quote_ident(real_table)} LIMIT {MAX_DISTINCT_SCAN}"
                    try:
                        _, rows, truncated = run_query(
                            con, sql, timeout_s=timeout_s, max_rows=MAX_DISTINCT_SCAN
                        )
                        if truncated:
                            # Column has high cardinality; skip mismatch hint rather than false-positive.
                            cache[(table_key, col_key)] = None
                        else:
                            cache[(table_key, col_key)] = {
                                r[0] for r in rows if isinstance(r[0], str)
                            }
                    except Exception:
                        cache[(table_key, col_key)] = None
                vals = cache[(table_key, col_key)]
                if vals is None:
                    continue
                stored |= vals
            if not stored or literal in stored:
                continue
            folded = _fold(literal)
            near = sorted(v for v in stored if folded and _fold(v) == folded)
            if near:
                hints.append(
                    f"Column {col.name} has no value '{literal}'. Stored spelling: "
                    + ", ".join(f"'{v}'" for v in near[:3])
                )
    finally:
        con.close()
    return hints


def looks_empty(rows: list[tuple], truncated: bool) -> bool:
    """No rows, or a single all-zero/NULL row (what COUNT/SUM return on no match)."""
    if truncated:
        return False
    return not rows or (len(rows) == 1 and all(v is None or v == 0 for v in rows[0]))


# ------------------------------------------------------------------ explanation
def explain(tree: exp.Expression, interpretation: dict | None, dialect: Dialect = "duckdb") -> str:
    def uniq(items):
        return list(dict.fromkeys(items))

    ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
    tables = uniq(t.name for t in tree.find_all(exp.Table) if t.name and t.name not in ctes)
    filters = uniq(w.this.sql(dialect) for w in tree.find_all(exp.Where))
    groups = uniq(e.sql(dialect) for g in tree.find_all(exp.Group) for e in g.expressions)
    parts = []
    if interpretation:
        parts.append(interpretation["paraphrased_spec"].rstrip(".") + ".")
    parts.append(f"Reads {', '.join(tables) or 'no tables'}.")
    if filters:
        parts.append(f"Keeps rows where {'; '.join(filters)}.")
    if groups:
        parts.append(f"Grouped by {', '.join(groups)}.")
    order, limit = tree.args.get("order"), tree.args.get("limit")
    if order:
        parts.append(f"Sorted by {', '.join(e.sql(dialect) for e in order.expressions)}.")
    if limit:
        parts.append(f"Limited to {limit.expression.sql(dialect)} rows.")
    return " ".join(parts)


def _plain(value):
    """Checkpoint state holds JSON-safe values only."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, (dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    return str(value)


def _with_evidence(base: str, evidence: str | None) -> str:
    if evidence and evidence.strip():
        return f"{base}\n\nHint:\n{evidence.strip()}"
    return base


# ------------------------------------------------------------------------ nodes
class Nodes:
    def __init__(
        self,
        llm: LLMClient,
        variant: Variant,
        db_path: Path | None = None,
        semantic_path: Path | None = None,
        dialect: str | None = None,
    ):
        self.llm, self.variant, self.db_path = llm, variant, db_path
        self.dialect: Dialect = detect_dialect(db_path, dialect)
        self.schema_info = inspect_schema(db_path, dialect=self.dialect)
        schema = format_schema(self.schema_info)
        self.allowed_tables = frozenset(t["name"].lower() for t in self.schema_info["tables"])
        self.rules: list[tuple[str, str, str | None, list[str]]] = []
        context_mode = "semantic" if variant.semantic else "schema"
        self.context_text = build_context(schema, context_mode, semantic_path)
        self.system = system_prompt(
            schema, context_mode, semantic_path, dialect=self.dialect
        )

    def _call(self, state: AgentState, system: str, user: str) -> tuple[str, dict]:
        r = self.llm.complete(system, user)
        return r.text, {
            "llm_calls": state["llm_calls"] + 1,
            "prompt_tokens": state["prompt_tokens"] + (r.prompt_tokens or 0),
            "completion_tokens": state["completion_tokens"] + (r.completion_tokens or 0),
            "llm_latency_s": state["llm_latency_s"] + r.latency_s,
        }

    def interpret(self, state: AgentState) -> dict:
        if not self.variant.gate:
            return {}
        hits = rule_hits(state["question"], self.rules)
        ctx = _with_evidence(self.context_text, state.get("evidence"))
        text, usage = self._call(state, GATE_PROMPT.format(context=ctx), state["question"])
        parsed = parse_interpretation(text)
        reasons = [reason for reason, _ in hits]
        sources = ["rule"] if hits else []
        if parsed is None:
            usage["warnings"] = state["warnings"] + [
                "Intent reply was not valid JSON; only rules applied."
            ]
        elif parsed.needs_confirmation or parsed.confidence < MIN_CONFIDENCE:
            reasons.append("model found the question ambiguous")
            sources.append("llm")
        interpretation = parsed or IntentInterpretation(
            confidence=0.0,
            needs_confirmation=bool(hits),
            paraphrased_spec=state["question"],
            resolved_query=state["question"],
        )
        if reasons:
            choices = interpretation.clarifying_choices or [c for _, cs in hits for c in cs]
            interpretation = interpretation.model_copy(
                update={"needs_confirmation": True, "clarifying_choices": choices}
            )
        return usage | {
            "interpretation": interpretation.model_dump(),
            "gate_reasons": reasons,
            "gate_source": "+".join(sources) or None,
        }

    def confirm(self, state: AgentState) -> dict:
        """Separate from interpret: LangGraph re-runs the interrupted node on
        resume, and this way the LLM is not called a second time."""
        if not state.get("gate_reasons"):
            return {}  # clear question: the generator gets the user's own words
        spec = state["interpretation"]
        payload = ClarificationRequired(
            question=state["question"],
            paraphrased_spec=spec["paraphrased_spec"],
            reasons=state["gate_reasons"],
            choices=spec["clarifying_choices"] or [],
            assumptions=spec["assumptions_made"],
        ).model_dump()
        if state["caller_type"] == "llm":
            return {"status": "clarification_required", "clarification": payload}

        reply = interrupt(payload)
        action = reply.get("action") if isinstance(reply, dict) else None
        if action == "approve":
            return {"resolved_query": spec["resolved_query"]}
        if action == "choose" and reply.get("choice"):
            return {"resolved_query": f"{state['question']}\nUser's clarification: {reply['choice']}"}
        if action == "edit" and reply.get("text"):
            return {"resolved_query": reply["text"]}
        return {"status": "cancelled"}

    def generate(self, state: AgentState) -> dict:
        user = state["resolved_query"]
        if state["error"]:
            user += (
                f"\n\nYour previous query:\n{state['sql']}\n\nProblem:\n{state['error']}\n"
                "Return a corrected query. SQL only."
            )
        system = _with_evidence(self.system, state.get("evidence"))
        text, usage = self._call(state, system, user)
        retries = state["retries"] + (1 if state["error"] else 0)
        return usage | {"sql": extract_sql(text), "retries": retries}

    def guard(self, state: AgentState) -> dict:
        try:
            validate(
                state["sql"],
                self.allowed_tables,
                dialect=self.dialect,
                db_path=self.db_path,
            )
        except GuardrailError as e:
            return self._failure(state, f"Guardrail: {e}", e.repairable, error_type=type(e).__name__)
        return {"error": None, "error_type": None}

    def execute(self, state: AgentState) -> dict:
        sql = state["sql"]
        try:
            columns, rows, truncated = execute_validated(
                sql, self.db_path, dialect=self.dialect
            )
        except Exception as e:  # Engine errors and timeouts feed the repair loop
            return self._failure(
                state,
                f"{type(e).__name__}: {e}"[:1500],
                True,
                error_type=type(e).__name__,
            )

        tree = validate(sql, self.allowed_tables, dialect=self.dialect, db_path=self.db_path)
        warnings = list(state["warnings"])
        if self.variant.repair and looks_empty(rows, truncated):
            hints = literal_mismatches(
                tree,
                self.db_path,
                self.allowed_tables,
                dialect=self.dialect,
                schema_info=self.schema_info,
            )
            repeated = any(a["sql"] == sql for a in state["attempts"])
            if hints and state["retries"] < MAX_RETRIES and not repeated:
                return self._failure(
                    state,
                    "Empty result, probably from a literal mismatch. " + " ".join(hints),
                    True,
                    error_type="LiteralMismatch",
                )
            warnings += hints
        return {
            "status": "ok",
            "error": None,
            "error_type": None,
            "columns": columns,
            "rows": [[_plain(v) for v in row] for row in rows],
            "truncated": truncated,
            "warnings": warnings,
            "explanation": explain(tree, state.get("interpretation"), dialect=self.dialect),
            "attempts": state["attempts"] + [{"sql": sql, "error": None}],
        }

    def _failure(
        self,
        state: AgentState,
        error: str,
        repairable: bool,
        error_type: str | None = None,
    ) -> dict:
        update = {
            "error": error,
            "error_type": error_type,
            "repairable": repairable,
            "attempts": state["attempts"] + [{"sql": state["sql"], "error": error}],
        }
        if not (self.variant.repair and repairable and state["retries"] < MAX_RETRIES):
            update["status"] = "failed"
        return update
