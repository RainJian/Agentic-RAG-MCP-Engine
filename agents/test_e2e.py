"""End-to-end integration tests for FastMCP servers, LangGraph CRAG, HITL, and FastAPI SSE."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.graph import AgenticRAGWorkflow
from agents.mcp_client import MultiServerMCPClient


async def test_mcp_servers_direct() -> None:
    print("\n=== [1/3] Testing FastMCP Servers Directly (Protocol + Security) ===")
    mcp = MultiServerMCPClient(prefer_http=False)

    # 1. SQL schema + SELECT + SQL injection block
    schema, log1 = await mcp.call_tool("sql", "get_schema", {})
    assert "corpus_papers" in schema["tables"], "Missing corpus_papers table"
    print(f"[SQL get_schema] tables={list(schema['tables'].keys())} ({log1['latency_ms']} ms)")

    res_sql, _ = await mcp.call_tool(
        "sql",
        "execute_sql",
        {
            "sql": "SELECT model_name, backend, p50_ms, p99_ms FROM accel_benchmarks WHERE batch_size=32 AND seq_len=128 ORDER BY model_name, p50_ms"
        },
    )
    print(f"[SQL SELECT] rows={res_sql['row_count']} sample={res_sql['rows'][:2]}")

    blocked = False
    try:
        await mcp.call_tool("sql", "execute_sql", {"sql": "DROP TABLE corpus_papers"})
    except Exception as exc:
        blocked = True
        print(f"[SQL Security OK] Blocked dangerous DDL: {exc}")
    assert blocked, "SQL security check failed to block DROP TABLE!"

    # 2. Sandbox isolated execution + chart generation + network block
    sb_code = (
        "import matplotlib.pyplot as plt, urllib.request\n"
        "net_blocked = False\n"
        "try:\n"
        "    urllib.request.urlopen('https://example.com', timeout=1)\n"
        "except Exception:\n"
        "    net_blocked = True\n"
        "plt.figure(figsize=(4,2.5))\n"
        "plt.bar(['PT','ORT','TRT'], [63.53, 73.86, 41.48])\n"
        "plt.title('Reranker B32x128 P50 (ms)')\n"
        "plt.savefig('/workspace/test_chart.png', dpi=120, bbox_inches='tight')\n"
        "print('NET_BLOCKED=', net_blocked)\n"
    )
    sb_res, log2 = await mcp.call_tool("sandbox", "execute_python", {"code": sb_code, "timeout_sec": 15})
    assert sb_res["exit_code"] == 0, f"Sandbox failed: {sb_res}"
    assert "NET_BLOCKED= True" in sb_res["stdout"]
    assert len(sb_res["artifacts"]) == 1
    print(f"[Sandbox OK] {sb_res['stdout'].strip()} | artifact={sb_res['artifacts'][0]} ({log2['latency_ms']} ms)")

    # 3. RAG MCP with TensorRT
    rag_res, log3 = await mcp.call_tool(
        "rag",
        "search_knowledge_base",
        {"query": "How does PagedAttention manage KV cache blocks in vLLM?", "top_k": 3},
    )
    assert len(rag_res["hits"]) == 3
    print(
        f"[RAG MCP OK] backend={rag_res['backend']} top1={rag_res['hits'][0]['citation']} "
        f"rerank={rag_res['hits'][0]['rerank_score']} ({log3['latency_ms']} ms)"
    )


async def test_langgraph_routes() -> None:
    print("\n=== [2/3] Testing LangGraph Multi-Agent Routes & CRAG & HITL ===")
    wf = AgenticRAGWorkflow(prefer_http_mcp=False)

    # Case A: RAG with citations
    res_rag = await wf.run(
        "How does Corrective RAG (CRAG) handle low-confidence retrieved documents?",
        thread_id="t_rag",
    )
    st_a = res_rag["state"]
    print(f"[Route RAG] route={st_a.get('route')} verdict={st_a.get('critic_verdict')} rewrites={st_a.get('rewrite_count')}")
    print(f"  Citations: {[c['citation'] for c in st_a.get('citations', [])[:3]]}")
    print(f"  Answer preview: {st_a.get('final_answer', '')[:220]}...")
    assert st_a.get("final_answer")

    # Case B: Out-of-scope query -> CRAG rewrite -> Safe Refusal
    res_refuse = await wf.run(
        "What is the weather forecast in Tokyo next Tuesday and the current gold price per ounce?",
        thread_id="t_refuse",
        max_rewrites=1,
    )
    st_b = res_refuse["state"]
    print(
        f"[Route Refusal] verdict={st_b.get('critic_verdict')} refused={st_b.get('refused')} "
        f"rewrites={st_b.get('rewrite_count')}"
    )
    print(f"  Refusal preview: {st_b.get('final_answer', '')[:220]}...")
    assert st_b.get("critic_verdict") == "insufficient" or st_b.get("refused")

    # Case C: NL2SQL Analytics
    res_sql = await wf.run(
        "Query the database to list the top 3 papers with the highest table_chunks count.",
        thread_id="t_sql",
    )
    st_c = res_sql["state"]
    print(f"[Route SQL] route={st_c.get('route')} sql_rows={st_c.get('sql_result', {}).get('row_count')}")
    print(f"  Answer preview: {st_c.get('final_answer', '')[:220]}...")
    assert st_c.get("sql_result", {}).get("row_count", 0) > 0

    # Case D: Hybrid Analysis + HITL interrupt & resume + Docker chart
    res_hitl = await wf.run(
        "Query accel_benchmarks for reranker at batch_size=32 and seq_len=128, then use Python to compute TensorRT speedup over PyTorch and plot a bar chart.",
        thread_id="t_hitl",
        enable_hitl=True,
    )
    print(f"[Route HITL] status={res_hitl['status']} interrupt={bool(res_hitl.get('interrupt'))}")
    if res_hitl["status"] == "interrupted":
        res_resumed = await wf.resume(thread_id="t_hitl", approved=True)
        st_d = res_resumed["state"]
        print(
            f"[HITL Resumed] artifacts={st_d.get('artifacts')} "
            f"stdout={st_d.get('sandbox_result', {}).get('stdout', '').strip()}"
        )
        print(f"  Answer preview: {st_d.get('final_answer', '')[:220]}...")
        assert st_d.get("final_answer")


def test_fastapi_sse() -> None:
    print("\n=== [3/3] Testing FastAPI Gateway & SSE Streaming ===")
    from api.server import app

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        print(f"[FastAPI /health] {h.json()}")

        with client.stream(
            "POST",
            "/v1/agent/stream",
            json={"query": "What is PagedAttention in vLLM?", "enable_hitl": False},
        ) as resp:
            assert resp.status_code == 200
            events = []
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    events.append(line.split(":", 1)[1].strip())
            print(f"[FastAPI SSE events] {events}")
            assert "done" in events


async def main() -> None:
    await test_mcp_servers_direct()
    await test_langgraph_routes()
    test_fastapi_sse()
    print("\nALL PHASE 3 E2E TESTS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
