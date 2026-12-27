"""interpret -> confirm -> generate -> guard -> execute, with a bounded repair edge."""
from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.config import LLMClient
from src.nodes import VARIANTS, Nodes, Variant
from src.state import AgentState, CallerType

DEFAULT_MAX_THREADS = 128


class BoundedMemorySaver(MemorySaver):
    """MemorySaver with thread-safe LRU eviction so long-running MCP or agent
    sessions do not accumulate unbounded checkpoints in RAM."""

    def __init__(self, max_threads: int = DEFAULT_MAX_THREADS, **kwargs: Any) -> None:
        if max_threads < 1:
            raise ValueError("max_threads must be >= 1")
        super().__init__(**kwargs)
        self.max_threads = max_threads
        self._order: OrderedDict[str, None] = OrderedDict()
        self._lock = threading.Lock()

    def _evict_thread(self, thread_id: str) -> None:
        if hasattr(self, "delete_thread"):
            self.delete_thread(thread_id)
        # Defensive cleanup across langgraph-checkpoint versions.
        storage = getattr(self, "storage", None)
        if storage is not None and thread_id in storage:
            del storage[thread_id]
        writes = getattr(self, "writes", None)
        if writes is not None:
            for k in [k for k in writes if k and k[0] == thread_id]:
                del writes[k]
        blobs = getattr(self, "blobs", None)
        if blobs is not None:
            for k in [k for k in blobs if k and k[0] == thread_id]:
                del blobs[k]
        transcripts = getattr(self, "transcripts", None)
        transcript_entries = getattr(self, "transcript_entries", None)
        if transcripts is not None:
            for k in [k for k in transcripts if k and k[0] == thread_id]:
                del transcripts[k]
                if transcript_entries is not None:
                    transcript_entries.pop(k, None)

    def _touch(self, thread_id: str | None) -> None:
        if not thread_id:
            return
        with self._lock:
            self._order[thread_id] = None
            self._order.move_to_end(thread_id)
            while len(self._order) > self.max_threads:
                oldest, _ = self._order.popitem(last=False)
                self._evict_thread(oldest)

    def put(self, config, checkpoint, metadata, new_versions):
        res = super().put(config, checkpoint, metadata, new_versions)
        self._touch((config.get("configurable") or {}).get("thread_id"))
        return res

    def put_writes(self, config, writes, task_id, task_path=""):
        res = super().put_writes(config, writes, task_id, task_path)
        self._touch((config.get("configurable") or {}).get("thread_id"))
        return res


def unified_payload(
    *,
    status: str,
    dialect: str | None = None,
    sql: str | None = None,
    columns: list[str] | None = None,
    rows: list[list] | None = None,
    truncated: bool = False,
    error: str | None = None,
    error_type: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build the unified response envelope shared by graph, CLI, and MCP."""
    safe_columns = list(columns) if columns is not None else []
    safe_rows = list(rows) if rows is not None else []
    payload: dict[str, Any] = {
        "status": status,
        "dialect": dialect,
        "sql": sql,
        "columns": safe_columns,
        "rows": safe_rows,
        "row_count": len(safe_rows),
        "truncated": bool(truncated),
        "error": error,
        "error_type": error_type,
    }
    payload.update(extra)
    return payload


def build_graph(
    llm: LLMClient,
    variant: Variant = VARIANTS["gate"],
    db_path: Path | None = None,
    semantic_path: Path | None = None,
    dialect: str | None = None,
    max_threads: int = DEFAULT_MAX_THREADS,
):
    n = Nodes(llm, variant, db_path, semantic_path, dialect=dialect)
    g = StateGraph(AgentState)
    for name in ("interpret", "confirm", "generate", "guard", "execute"):
        g.add_node(name, getattr(n, name))
    g.add_edge(START, "interpret")
    g.add_edge("interpret", "confirm")
    g.add_conditional_edges(
        "confirm",
        lambda s: END if s.get("status") in ("clarification_required", "cancelled") else "generate",
        ["generate", END],
    )
    g.add_edge("generate", "guard")

    def after_guard(s: AgentState):
        if not s["error"]:
            return "execute"
        return END if s.get("status") == "failed" else "generate"

    g.add_conditional_edges("guard", after_guard, ["execute", "generate", END])
    g.add_conditional_edges(
        "execute",
        lambda s: END if s.get("status") in ("ok", "failed") else "generate",
        ["generate", END],
    )
    graph = g.compile(checkpointer=BoundedMemorySaver(max_threads=max_threads))
    graph.system_prompt = n.system  # hashed into eval reports
    graph.dialect = n.dialect
    return graph


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _trace(out: dict) -> dict:
    keys = (
        "retries",
        "attempts",
        "gate_source",
        "gate_reasons",
        "llm_calls",
        "prompt_tokens",
        "completion_tokens",
        "llm_latency_s",
    )
    return {k: out.get(k) for k in keys}


def _result(out: dict, thread_id: str, dialect: str | None = None) -> dict:
    if out.get("__interrupt__"):
        return unified_payload(
            status="awaiting_confirmation",
            dialect=dialect,
            thread_id=thread_id,
            spec=out["__interrupt__"][0].value,
            trace=_trace(out),
        )
    status = out["status"]
    if status == "ok":
        return unified_payload(
            status=status,
            dialect=dialect,
            sql=out.get("sql"),
            columns=out.get("columns", []),
            rows=out.get("rows", []),
            truncated=out.get("truncated", False),
            thread_id=thread_id,
            explanation=out.get("explanation", ""),
            warnings=out.get("warnings", []),
            trace=_trace(out),
        )
    if status == "failed":
        return unified_payload(
            status=status,
            dialect=dialect,
            sql=out.get("sql"),
            error=out.get("error"),
            error_type=out.get("error_type"),
            thread_id=thread_id,
            trace=_trace(out),
        )
    if status == "clarification_required":
        return unified_payload(
            status=status,
            dialect=dialect,
            thread_id=thread_id,
            clarification=out.get("clarification"),
            trace=_trace(out),
        )
    return unified_payload(
        status=status,
        dialect=dialect,
        thread_id=thread_id,
        trace=_trace(out),
    )


def ask(
    graph,
    question: str,
    caller_type: CallerType,
    thread_id: str | None = None,
    evidence: str | None = None,
) -> dict:
    if caller_type not in ("human", "llm"):
        raise ValueError("caller_type must be 'human' or 'llm'")
    thread_id = thread_id or uuid.uuid4().hex
    state: AgentState = {  # every field reset, so a reused thread carries nothing over
        "question": question,
        "evidence": evidence,
        "caller_type": caller_type,
        "resolved_query": question,
        "interpretation": None,
        "gate_reasons": [],
        "gate_source": None,
        "sql": None,
        "error": None,
        "error_type": None,
        "repairable": False,
        "retries": 0,
        "attempts": [],
        "status": "",
        "columns": [],
        "rows": [],
        "truncated": False,
        "warnings": [],
        "explanation": "",
        "clarification": None,
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "llm_latency_s": 0.0,
    }
    return _result(
        graph.invoke(state, _config(thread_id)),
        thread_id,
        dialect=getattr(graph, "dialect", None),
    )


def resume(graph, thread_id: str, reply: dict) -> dict:
    """reply: {"action": "approve"} | {"action": "choose", "choice": ...}
    | {"action": "edit", "text": ...}. Anything else cancels."""
    if not graph.get_state(_config(thread_id)).next:
        raise ValueError(f"Thread {thread_id} is not waiting for confirmation")
    return _result(
        graph.invoke(Command(resume=reply), _config(thread_id)),
        thread_id,
        dialect=getattr(graph, "dialect", None),
    )
