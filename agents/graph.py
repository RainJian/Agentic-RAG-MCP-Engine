"""LangGraph Multi-Agent Corrective RAG + MCP Tool Orchestration Graph."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, AsyncIterator

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from openai import AsyncOpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.mcp_client import MultiServerMCPClient
from agents.prompts import (
    CRITIC_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    SANDBOX_CODE_SYSTEM_PROMPT,
    SQL_SYSTEM_PROMPT,
    SYNTHESIZER_SYSTEM_PROMPT,
)
from agents.state import AgentState
from configs import load_settings


def _sanitize_python_code(code: str) -> str:
    """Fix common LLM JSON double-escaped newline artifacts if code fails syntax check."""
    code = code.strip()
    try:
        compile(code, "<sandbox>", "exec")
        return code
    except SyntaxError:
        unescaped = code.replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'")
        try:
            compile(unescaped, "<sandbox>", "exec")
            return unescaped
        except SyntaxError:
            return code


def _extract_json(raw: str) -> dict[str, Any]:
    """Robustly parse JSON object from LLM output (handles markdown fences)."""
    txt = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, re.DOTALL)
    if fence:
        txt = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", txt, re.DOTALL)
        if brace:
            txt = brace.group(1)
    return json.loads(txt)


class AgenticRAGWorkflow:
    """Compiles and runs the LangGraph state machine backed by vLLM + 3 FastMCP servers."""

    def __init__(
        self,
        settings: dict[str, Any] | None = None,
        model_name: str | None = None,
        prefer_http_mcp: bool = True,
    ) -> None:
        self.settings = settings or load_settings()
        llm_cfg = self.settings["llm"]
        self.model_name = model_name or llm_cfg["model_name"]
        self.llm = AsyncOpenAI(
            base_url=llm_cfg["vllm_base_url"],
            api_key="EMPTY",
            timeout=120.0,
        )
        self.mcp = MultiServerMCPClient(prefer_http=prefer_http_mcp)
        self.min_rerank_score = float(self.settings["retrieval"]["min_rerank_score"])
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    async def _chat_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        resp = await self.llm.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=1536,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content or "{}"
        try:
            return _extract_json(content)
        except Exception:
            return {}

    async def _planner_node(self, state: AgentState) -> dict[str, Any]:
        query = state["query"]
        data = await self._chat_json(
            PLANNER_SYSTEM_PROMPT,
            f"User query:\n{query}",
        )
        route = data.get("route", "rag")
        if route not in ("rag", "sql", "sandbox", "hybrid_analysis"):
            route = "rag"

        return {
            "route": route,
            "plan": str(data.get("plan", "Execute retrieval and synthesis.")),
            "search_query": str(data.get("search_query") or query),
            "sql_hint": str(data.get("sql_hint") or ""),
            "python_task": str(data.get("python_task") or ""),
            "rewrite_count": int(state.get("rewrite_count", 0)),
            "max_rewrites": int(state.get("max_rewrites", 2)),
            "trace_events": [
                {
                    "node": "planner",
                    "route": route,
                    "plan": data.get("plan", ""),
                }
            ],
        }

    async def _rag_retrieve_node(self, state: AgentState) -> dict[str, Any]:
        q = state.get("search_query") or state["query"]
        payload, log = await self.mcp.call_tool(
            "rag",
            "search_knowledge_base",
            {
                "query": q,
                "top_k": int(self.settings["retrieval"]["rerank_top_k"]),
                "mode": "hybrid_rerank",
            },
        )
        hits = payload.get("hits", [])
        return {
            "retrieved_docs": hits,
            "tool_logs": [log],
            "trace_events": [
                {
                    "node": "rag_retrieve",
                    "query": q,
                    "hits": len(hits),
                    "timings": payload.get("timings", {}),
                }
            ],
        }

    async def _critic_node(self, state: AgentState) -> dict[str, Any]:
        query = state["query"]
        docs = state.get("retrieved_docs") or []
        rewrite_count = int(state.get("rewrite_count", 0))
        max_rewrites = int(state.get("max_rewrites", 2))

        max_score = max(
            ((d.get("rerank_score") or 0.0) for d in docs),
            default=0.0,
        )

        # Deterministic score gate first
        if not docs or max_score < self.min_rerank_score:
            if rewrite_count < max_rewrites:
                # Let LLM suggest a better search query
                res = await self._chat_json(
                    CRITIC_SYSTEM_PROMPT,
                    f"User query: {query}\n"
                    f"Max rerank score={max_score:.4f} (< threshold {self.min_rerank_score}).\n"
                    f"Rewrite count: {rewrite_count}/{max_rewrites}.",
                )
                rewritten = str(res.get("rewritten_query") or query).strip()
                verdict = res.get("verdict", "rewrite")
                if verdict == "insufficient":
                    return {
                        "critic_verdict": "insufficient",
                        "critic_reason": str(
                            res.get("reason", "Query is out of scope for the indexed papers.")
                        ),
                        "refused": True,
                        "trace_events": [
                            {"node": "critic", "verdict": "insufficient", "max_score": max_score}
                        ],
                    }
                return {
                    "critic_verdict": "rewrite",
                    "critic_reason": f"Low rerank score ({max_score:.3f}); rewriting query.",
                    "search_query": rewritten,
                    "rewrite_count": rewrite_count + 1,
                    "trace_events": [
                        {
                            "node": "critic",
                            "verdict": "rewrite",
                            "rewritten_query": rewritten,
                            "attempt": rewrite_count + 1,
                        }
                    ],
                }
            return {
                "critic_verdict": "insufficient",
                "critic_reason": f"No evidence above threshold ({max_score:.3f}) after {rewrite_count} rewrites.",
                "refused": True,
                "trace_events": [
                    {"node": "critic", "verdict": "insufficient", "max_score": max_score}
                ],
            }

        # LLM semantic relevance check on top snippets
        snippets = "\n\n".join(
            f"[{i}] {d['citation']} (rerank={d.get('rerank_score')}):\n{d['text'][:1100]}"
            for i, d in enumerate(docs[:4], start=1)
        )
        res = await self._chat_json(
            CRITIC_SYSTEM_PROMPT,
            f"User query: {query}\nRewrite count: {rewrite_count}/{max_rewrites}\n\n"
            f"Retrieved chunks:\n{snippets}",
        )
        verdict = res.get("verdict", "sufficient")
        if verdict not in ("sufficient", "rewrite", "insufficient"):
            verdict = "sufficient"
        # Confidence guardrail: high reranker score should not be falsely refused
        if verdict == "insufficient" and max_score >= 0.55:
            verdict = "sufficient"
        if verdict == "rewrite" and rewrite_count >= max_rewrites:
            verdict = "sufficient" if max_score >= 0.35 else "insufficient"

        updates: dict[str, Any] = {
            "critic_verdict": verdict,
            "critic_reason": str(res.get("reason", "")),
            "trace_events": [
                {
                    "node": "critic",
                    "verdict": verdict,
                    "max_score": max_score,
                    "reason": res.get("reason", ""),
                }
            ],
        }
        if verdict == "rewrite":
            updates["search_query"] = str(res.get("rewritten_query") or query).strip()
            updates["rewrite_count"] = rewrite_count + 1
        elif verdict == "insufficient":
            updates["refused"] = True
        return updates

    async def _sql_execute_node(self, state: AgentState) -> dict[str, Any]:
        schema_payload, schema_log = await self.mcp.call_tool("sql", "get_schema", {})
        logs = [schema_log]

        hint = state.get("sql_hint") or state["query"]
        prompt = (
            f"Database Schema:\n{json.dumps(schema_payload.get('tables', {}), indent=2)}\n\n"
            f"User Question: {state['query']}\n"
            f"Focus Hint: {hint}"
        )
        sql_obj = await self._chat_json(SQL_SYSTEM_PROMPT, prompt)
        sql = str(sql_obj.get("sql", "")).strip()
        # Ensure benchmark comparison queries don't drop backends via narrow LIMIT 1/2
        if "accel_benchmarks" in sql.lower() and not any(
            k in state["query"].lower() for k in ("top 1", "top 2", "fastest single", "lowest single")
        ):
            sql = re.sub(r"\s+LIMIT\s+[12]\b", " LIMIT 20", sql, flags=re.IGNORECASE)

        sql_res: dict[str, Any] = {}
        for attempt in range(2):
            try:
                sql_res, exec_log = await self.mcp.call_tool(
                    "sql", "execute_sql", {"sql": sql, "max_rows": 50}
                )
                logs.append(exec_log)
                break
            except Exception as exc:
                logs.append(
                    {
                        "server": "sql",
                        "tool": "execute_sql",
                        "args": {"sql": sql},
                        "ok": False,
                        "error": str(exc),
                    }
                )
                if attempt == 0:
                    fix = await self._chat_json(
                        SQL_SYSTEM_PROMPT,
                        f"{prompt}\n\nPrevious SQL failed:\n{sql}\nError: {exc}\nFix it.",
                    )
                    sql = str(fix.get("sql", "")).strip()
                else:
                    sql_res = {"error": str(exc), "rows": []}

        return {
            "sql_result": sql_res,
            "tool_logs": logs,
            "trace_events": [
                {
                    "node": "sql_execute",
                    "sql": sql,
                    "rows": sql_res.get("row_count", 0),
                }
            ],
        }

    async def _sandbox_prepare_node(self, state: AgentState) -> dict[str, Any]:
        ctx_parts = [f"User query: {state['query']}"]
        if state.get("python_task"):
            ctx_parts.append(f"Python task: {state['python_task']}")
        if state.get("sql_result"):
            ctx_parts.append(
                f"SQL result:\n{json.dumps(state['sql_result'], ensure_ascii=False)[:2500]}"
            )
        if state.get("retrieved_docs"):
            doc_txt = "\n".join(
                f"{d['citation']}: {d['text'][:450]}"
                for d in (state.get("retrieved_docs") or [])[:3]
            )
            ctx_parts.append(f"Retrieved paper excerpts:\n{doc_txt}")

        code_prompt = "\n\n".join(ctx_parts)
        if not (state.get("sql_result") or {}).get("rows") and state.get("sql_hint"):
            raise_hint = "Note: SQL returned empty rows — still write valid plotting code if inputs exist, or report missing data."
            code_prompt = f"{code_prompt}\n\n{raise_hint}"
        code_obj = await self._chat_json(SANDBOX_CODE_SYSTEM_PROMPT, code_prompt)
        code = _sanitize_python_code(str(code_obj.get("code", "print('No code generated')")))
        sql_rows = (state.get("sql_result") or {}).get("rows")
        if sql_rows and re.search(r"\brows\b", code) and not re.search(r"\brows\s*=", code):
            code = f"rows = {json.dumps(sql_rows, ensure_ascii=False)}\n" + code
        try:
            compile(code, "<sandbox>", "exec")
        except SyntaxError as syn_err:
            fix_obj = await self._chat_json(
                SANDBOX_CODE_SYSTEM_PROMPT,
                f"{code_prompt}\n\nPrevious Python code had SyntaxError: {syn_err}\n"
                f"Broken code:\n{code}\nReturn valid, complete Python code.",
            )
            code = _sanitize_python_code(str(fix_obj.get("code", code)))
            if sql_rows and re.search(r"\brows\b", code) and not re.search(r"\brows\s*=", code):
                code = f"rows = {json.dumps(sql_rows, ensure_ascii=False)}\n" + code

        approved = True
        if state.get("enable_hitl") and not state.get("approved"):
            decision = interrupt(
                {
                    "type": "sandbox_approval",
                    "message": "Approve executing generated Python code in isolated Docker sandbox?",
                    "code": code,
                }
            )
            approved = bool(
                isinstance(decision, dict) and decision.get("approved", False)
            )

        return {
            "pending_code": code,
            "approved": approved,
            "trace_events": [
                {"node": "sandbox_prepare", "approved": approved, "code_len": len(code)}
            ],
        }

    async def _sandbox_execute_node(self, state: AgentState) -> dict[str, Any]:
        if state.get("enable_hitl") and not state.get("approved", True):
            return {
                "sandbox_result": {"skipped": True, "reason": "User rejected execution."},
                "artifacts": [],
                "trace_events": [{"node": "sandbox_execute", "skipped": True}],
            }

        code = state.get("pending_code", "")
        res, log = await self.mcp.call_tool(
            "sandbox", "execute_python", {"code": code, "timeout_sec": 15}
        )
        logs = [log]
        if res.get("exit_code") != 0 and not res.get("timed_out"):
            err_txt = res.get("stderr") or res.get("stdout") or "Runtime error"
            fix_obj = await self._chat_json(
                SANDBOX_CODE_SYSTEM_PROMPT,
                f"User query: {state['query']}\n"
                f"SQL result: {json.dumps(state.get('sql_result') or {}, ensure_ascii=False)[:1800]}\n"
                f"Previous Python failed with:\n{err_txt[:1000]}\n"
                f"Code:\n{code}\nFix the Python code cleanly and save /workspace/chart.png if plotting.",
            )
            fixed_code = _sanitize_python_code(str(fix_obj.get("code", "")))
            try:
                compile(fixed_code, "<sandbox>", "exec")
            except SyntaxError as syn_err:
                fix2 = await self._chat_json(
                    SANDBOX_CODE_SYSTEM_PROMPT,
                    f"Fix SyntaxError ({syn_err}) in:\n{fixed_code}\nReturn valid JSON {{\"code\": ...}}.",
                )
                fixed_code = _sanitize_python_code(str(fix2.get("code", fixed_code)))
            if fixed_code and fixed_code != code:
                res, log2 = await self.mcp.call_tool(
                    "sandbox", "execute_python", {"code": fixed_code, "timeout_sec": 15}
                )
                logs.append(log2)
        return {
            "sandbox_result": res,
            "artifacts": res.get("artifacts", []),
            "tool_logs": logs,
            "trace_events": [
                {
                    "node": "sandbox_execute",
                    "exit_code": res.get("exit_code"),
                    "artifacts": res.get("artifacts", []),
                }
            ],
        }

    async def _synthesizer_node(self, state: AgentState) -> dict[str, Any]:
        query = state["query"]
        docs = state.get("retrieved_docs") or []
        sql_res = state.get("sql_result")
        sb_res = state.get("sandbox_result")
        verdict = state.get("critic_verdict", "sufficient")

        parts = [f"User Question: {query}"]
        if verdict == "insufficient" and not sql_res and not sb_res:
            parts.append(
                f"CRAG Critic Verdict: INSUFFICIENT EVIDENCE ({state.get('critic_reason', '')}). "
                "Do NOT fabricate an answer; clearly state that the indexed 56 AI/LLM/Infra papers "
                "do not contain verified evidence for this query."
            )
        if docs and verdict != "insufficient":
            # Keep top 4 parent chunks bounded (~450 tokens each) so prompt + max_tokens fits <= 4096
            doc_block = "\n\n".join(
                f"Source {i}: {d['citation']} (section: {d['section']}, rerank={d.get('rerank_score')})\n"
                f"{d['text'][:1600]}"
                for i, d in enumerate(docs[:4], start=1)
            )
            parts.append(f"Retrieved Paper Contexts:\n{doc_block}")
        if sql_res:
            parts.append(
                f"SQL Analytics Result:\n{json.dumps(sql_res, ensure_ascii=False, indent=2)[:2200]}"
            )
        if sb_res:
            parts.append(
                f"Python Sandbox Execution Result:\n{json.dumps(sb_res, ensure_ascii=False, indent=2)[:1800]}"
            )

        user_msg = "\n\n---\n\n".join(parts)
        if len(user_msg) > 8500:
            user_msg = user_msg[:8500] + "\n...[truncated]"

        resp = await self.llm.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYNTHESIZER_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1,
            max_tokens=768,
        )
        answer = (resp.choices[0].message.content or "").strip()
        # Remove broken markdown image tags pointing to local filesystem paths; UI renders artifacts directly
        answer = re.sub(r"!\[[^\]]*\]\([^)]+\)\n?", "", answer).strip()

        citations: list[dict[str, Any]] = []
        if verdict != "insufficient":
            for d in docs:
                citations.append(
                    {
                        "citation": d.get("citation"),
                        "doc_name": d.get("doc_name"),
                        "page_num": d.get("page_num"),
                        "section": d.get("section"),
                        "rerank_score": d.get("rerank_score"),
                    }
                )

        return {
            "final_answer": answer,
            "citations": citations,
            "trace_events": [{"node": "synthesizer", "answer_chars": len(answer)}],
        }

    @staticmethod
    def _route_after_planner(state: AgentState) -> str:
        route = state.get("route", "rag")
        if route == "sql":
            return "sql_execute"
        if route == "sandbox":
            return "sandbox_prepare"
        if route == "hybrid_analysis":
            if state.get("sql_hint"):
                return "sql_execute"
            return "rag_retrieve"
        return "rag_retrieve"

    @staticmethod
    def _route_after_critic(state: AgentState) -> str:
        verdict = state.get("critic_verdict", "sufficient")
        if verdict == "rewrite":
            return "rag_retrieve"
        if verdict == "insufficient":
            return "synthesizer"
        if state.get("route") == "hybrid_analysis":
            if state.get("sql_hint") and not state.get("sql_result"):
                return "sql_execute"
            if state.get("python_task"):
                return "sandbox_prepare"
        return "synthesizer"

    @staticmethod
    def _route_after_sql(state: AgentState) -> str:
        if state.get("route") == "hybrid_analysis" and state.get("python_task"):
            return "sandbox_prepare"
        return "synthesizer"

    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("planner", self._planner_node)
        g.add_node("rag_retrieve", self._rag_retrieve_node)
        g.add_node("critic", self._critic_node)
        g.add_node("sql_execute", self._sql_execute_node)
        g.add_node("sandbox_prepare", self._sandbox_prepare_node)
        g.add_node("sandbox_execute", self._sandbox_execute_node)
        g.add_node("synthesizer", self._synthesizer_node)

        g.add_edge(START, "planner")
        g.add_conditional_edges(
            "planner",
            self._route_after_planner,
            {
                "rag_retrieve": "rag_retrieve",
                "sql_execute": "sql_execute",
                "sandbox_prepare": "sandbox_prepare",
            },
        )
        g.add_edge("rag_retrieve", "critic")
        g.add_conditional_edges(
            "critic",
            self._route_after_critic,
            {
                "rag_retrieve": "rag_retrieve",
                "sql_execute": "sql_execute",
                "sandbox_prepare": "sandbox_prepare",
                "synthesizer": "synthesizer",
            },
        )
        g.add_conditional_edges(
            "sql_execute",
            self._route_after_sql,
            {
                "sandbox_prepare": "sandbox_prepare",
                "synthesizer": "synthesizer",
            },
        )
        g.add_edge("sandbox_prepare", "sandbox_execute")
        g.add_edge("sandbox_execute", "synthesizer")
        g.add_edge("synthesizer", END)

        return g.compile(checkpointer=self.checkpointer)

    async def run(
        self,
        query: str,
        thread_id: str = "default",
        enable_hitl: bool = False,
        max_rewrites: int = 2,
    ) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        initial: AgentState = {
            "query": query,
            "enable_hitl": enable_hitl,
            "max_rewrites": max_rewrites,
            "rewrite_count": 0,
            "tool_logs": [],
            "trace_events": [],
            "refused": False,
        }
        result = await self.graph.ainvoke(initial, config=config)
        if "__interrupt__" in result:
            return {
                "status": "interrupted",
                "thread_id": thread_id,
                "interrupt": result["__interrupt__"][0].value,
                "state": result,
            }
        return {"status": "completed", "thread_id": thread_id, "state": result}

    async def resume(self, thread_id: str, approved: bool) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        result = await self.graph.ainvoke(
            Command(resume={"approved": approved}), config=config
        )
        return {"status": "completed", "thread_id": thread_id, "state": result}

    async def stream_events(
        self,
        query: str,
        thread_id: str = "default",
        enable_hitl: bool = False,
        max_rewrites: int = 2,
    ) -> AsyncIterator[dict[str, Any]]:
        config = {"configurable": {"thread_id": thread_id}}
        initial: AgentState = {
            "query": query,
            "enable_hitl": enable_hitl,
            "max_rewrites": max_rewrites,
            "rewrite_count": 0,
            "tool_logs": [],
            "trace_events": [],
            "refused": False,
        }
        async for update in self.graph.astream(initial, config=config, stream_mode="updates"):
            for node_name, node_out in update.items():
                if node_name == "__interrupt__":
                    intr = node_out[0].value if isinstance(node_out, (list, tuple)) else node_out
                    yield {"event": "hitl_interrupt", "data": intr}
                else:
                    yield {"event": "node_update", "node": node_name, "data": node_out}

        final_snap = await self.graph.aget_state(config)
        if not final_snap.next:
            yield {"event": "done", "state": dict(final_snap.values)}
