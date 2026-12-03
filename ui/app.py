"""Streamlit interactive UI for Agentic-RAG-MCP-Engine (SSE streaming, HITL, MCP logs, citations)."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
import streamlit as st

API_BASE = os.environ.get("AGENTIC_API_URL", "http://127.0.0.1:8080")

st.set_page_config(
    page_title="Agentic-RAG-MCP-Engine",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Agentic-RAG-MCP-Engine")
st.caption(
    "Hybrid RAG (Qdrant + BGE-M3 + TensorRT FP16) · FastMCP (RAG / Docker Sandbox / DuckDB SQL) · LangGraph CRAG · vLLM + DPO LoRA"
)

with st.sidebar:
    st.header("⚙️ Engine Controls")
    api_url = st.text_input("FastAPI Gateway", value=API_BASE)
    model_choice = st.selectbox(
        "LLM Serving Model",
        options=["qwen2.5-7b-instruct-awq", "dpo_agent", "sft_agent"],
        index=1,
        help="Switch between base AWQ model, DPO LoRA adapter, and SFT LoRA control group.",
    )
    enable_hitl = st.checkbox("Enable HITL before Python Sandbox", value=True)
    max_rewrites = st.slider("Max CRAG Query Rewrites", min_value=0, max_value=3, value=2)

    if st.button("Check API Health"):
        try:
            r = httpx.get(f"{api_url}/health", timeout=5.0)
            st.json(r.json())
        except Exception as exc:
            st.error(f"API unreachable: {exc}")

    st.divider()
    st.subheader("💡 Quick Prompts")
    presets = [
        "How does PagedAttention in vLLM reduce KV cache memory waste?",
        "Query the database for the top 5 papers with the most table_chunks.",
        "Query accel_benchmarks for reranker at batch_size=32, seq_len=128, compute TensorRT speedup over PyTorch, and plot a bar chart.",
        "What is tomorrow's weather in Tokyo and current gold price?",
    ]
    for idx, p in enumerate(presets):
        if st.button(f"Preset {idx + 1}", key=f"preset_{idx}"):
            st.session_state["draft_prompt"] = p


if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "pending_hitl" not in st.session_state:
    st.session_state["pending_hitl"] = None


def _render_assistant_extras(msg: dict[str, Any], api_base: str) -> None:
    if msg.get("trace"):
        with st.expander("🧭 LangGraph Execution Trace & MCP Tool Logs", expanded=False):
            st.json({"nodes": msg["trace"], "tool_logs": msg.get("tool_logs", [])})
    if msg.get("citations"):
        with st.expander(f"📚 Citations ({len(msg['citations'])})", expanded=False):
            for c in msg["citations"]:
                sec_clean = str(c.get("section", "")).replace("**", "").replace("*", "").replace("_", " ").strip()
                st.markdown(
                    f"- **{c.get('citation')}** — `{sec_clean}` (rerank={c.get('rerank_score')})"
                )
    for art in msg.get("artifacts", []):
        if str(art).lower().endswith((".png", ".jpg", ".jpeg")):
            try:
                img_resp = httpx.get(f"{api_base}/v1/artifacts", params={"path": art}, timeout=10.0)
                if img_resp.status_code == 200:
                    st.image(img_resp.content, caption=os.path.basename(art))
            except Exception:
                st.info(f"Artifact saved at: {art}")


for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            _render_assistant_extras(msg, api_url)


# Handle HITL approval gate if paused
if st.session_state.get("pending_hitl"):
    hitl = st.session_state["pending_hitl"]
    st.warning("⏸️ Human-in-the-Loop Approval Required before Docker Sandbox Execution")
    st.code(hitl["interrupt"].get("code", ""), language="python")
    col1, col2 = st.columns(2)
    if col1.button("✅ Approve & Run Sandbox", type="primary"):
        resp = httpx.post(
            f"{api_url}/v1/agent/resume",
            json={"thread_id": hitl["thread_id"], "approved": True},
            timeout=120.0,
        ).json()
        st.session_state["pending_hitl"] = None
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": resp.get("final_answer", ""),
                "citations": resp.get("citations", []),
                "tool_logs": resp.get("tool_logs", []),
                "artifacts": resp.get("artifacts", []),
                "trace": hitl.get("trace", []),
            }
        )
        st.rerun()
    if col2.button("❌ Reject Execution"):
        resp = httpx.post(
            f"{api_url}/v1/agent/resume",
            json={"thread_id": hitl["thread_id"], "approved": False},
            timeout=120.0,
        ).json()
        st.session_state["pending_hitl"] = None
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": resp.get("final_answer", ""),
                "citations": resp.get("citations", []),
                "tool_logs": resp.get("tool_logs", []),
                "artifacts": resp.get("artifacts", []),
                "trace": hitl.get("trace", []),
            }
        )
        st.rerun()


default_val = st.session_state.pop("draft_prompt", "")
prompt = st.chat_input("Ask about AI papers, benchmark analytics, or request Python analysis...") or default_val

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_box = st.status("Running LangGraph Multi-Agent Pipeline...", expanded=True)
        trace_nodes: list[dict[str, Any]] = []
        final_state: dict[str, Any] = {}
        interrupted_payload: dict[str, Any] | None = None
        thread_id = ""

        with httpx.Client(timeout=180.0) as client:
            with client.stream(
                "POST",
                f"{api_url}/v1/agent/stream",
                json={
                    "query": prompt,
                    "enable_hitl": enable_hitl,
                    "max_rewrites": max_rewrites,
                    "model_name": model_choice,
                },
            ) as stream_resp:
                cur_event = "message"
                for line in stream_resp.iter_lines():
                    if line.startswith("event:"):
                        cur_event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        payload_str = line.split(":", 1)[1].strip()
                        if not payload_str:
                            continue
                        payload = json.loads(payload_str)
                        if cur_event == "session":
                            thread_id = payload.get("thread_id", "")
                        elif cur_event == "node_update":
                            node = payload.get("node", "")
                            status_box.write(f"✓ Node `{node}` completed")
                            trace_nodes.append({"node": node, "summary": payload.get("data", {})})
                        elif cur_event == "hitl_interrupt":
                            interrupted_payload = payload.get("data", {})
                            status_box.update(label="Paused for Human Approval", state="running")
                        elif cur_event == "done":
                            final_state = payload.get("state", {})
                            status_box.update(label="Completed", state="complete")

        if interrupted_payload is not None:
            st.session_state["pending_hitl"] = {
                "thread_id": thread_id,
                "interrupt": interrupted_payload,
                "trace": trace_nodes,
            }
            st.rerun()
        else:
            answer = final_state.get("final_answer", "")
            st.markdown(answer)
            assistant_msg = {
                "role": "assistant",
                "content": answer,
                "citations": final_state.get("citations", []),
                "tool_logs": final_state.get("tool_logs", []),
                "artifacts": final_state.get("artifacts", []),
                "trace": trace_nodes,
            }
            _render_assistant_extras(assistant_msg, api_url)
            st.session_state["messages"].append(assistant_msg)
