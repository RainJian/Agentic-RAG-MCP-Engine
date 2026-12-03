"""LangGraph state schema for Agentic-RAG-MCP-Engine."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict


class AgentState(TypedDict, total=False):
    query: str
    route: Literal["rag", "sql", "sandbox", "hybrid_analysis"]
    plan: str
    search_query: str
    sql_hint: str
    python_task: str

    rewrite_count: int
    max_rewrites: int

    retrieved_docs: list[dict[str, Any]]
    sql_result: dict[str, Any]
    pending_code: str
    sandbox_result: dict[str, Any]

    critic_verdict: Literal["sufficient", "rewrite", "insufficient"]
    critic_reason: str

    enable_hitl: bool
    approved: bool
    awaiting_approval: bool

    tool_logs: Annotated[list[dict[str, Any]], operator.add]
    trace_events: Annotated[list[dict[str, Any]], operator.add]

    final_answer: str
    citations: list[dict[str, Any]]
    artifacts: list[str]
    refused: bool
