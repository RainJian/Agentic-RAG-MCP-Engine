"""FastAPI Gateway with SSE streaming and HITL resume for Agentic-RAG-MCP-Engine."""

from __future__ import annotations

import json
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.graph import AgenticRAGWorkflow
from configs import load_settings

_WORKFLOW: AgenticRAGWorkflow | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _WORKFLOW
    settings = load_settings()
    # Pre-warm TensorRT BGE-M3 + BGE-Reranker in-process so first UI query is fast
    from mcp_servers.rag_mcp import get_retriever

    get_retriever()
    _WORKFLOW = AgenticRAGWorkflow(settings=settings, prefer_http_mcp=False)
    yield


app = FastAPI(
    title="Agentic-RAG-MCP-Engine API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    thread_id: str | None = None
    enable_hitl: bool = False
    max_rewrites: int = Field(default=2, ge=0, le=4)
    model_name: str | None = None


class ResumeRequest(BaseModel):
    thread_id: str
    approved: bool


def _get_workflow(model_name: str | None = None) -> AgenticRAGWorkflow:
    global _WORKFLOW
    if _WORKFLOW is None:
        _WORKFLOW = AgenticRAGWorkflow(prefer_http_mcp=True)
    if model_name and model_name != _WORKFLOW.model_name:
        _WORKFLOW.model_name = model_name
    return _WORKFLOW


@app.get("/health")
async def health() -> dict[str, Any]:
    wf = _get_workflow()
    return {
        "status": "ok",
        "model": wf.model_name,
        "vllm_url": wf.settings["llm"]["vllm_base_url"],
        "accel_backend": wf.settings["models"]["accel_backend"],
    }


@app.post("/v1/agent/query")
async def query_sync(req: QueryRequest) -> dict[str, Any]:
    wf = _get_workflow(req.model_name)
    tid = req.thread_id or uuid.uuid4().hex[:12]
    res = await wf.run(
        query=req.query,
        thread_id=tid,
        enable_hitl=req.enable_hitl,
        max_rewrites=req.max_rewrites,
    )
    st = res["state"]
    return {
        "status": res["status"],
        "thread_id": tid,
        "interrupt": res.get("interrupt"),
        "route": st.get("route"),
        "plan": st.get("plan"),
        "critic_verdict": st.get("critic_verdict"),
        "rewrite_count": st.get("rewrite_count", 0),
        "refused": st.get("refused", False),
        "final_answer": st.get("final_answer", ""),
        "citations": st.get("citations", []),
        "tool_logs": st.get("tool_logs", []),
        "artifacts": st.get("artifacts", []),
    }


@app.post("/v1/agent/stream")
async def query_stream(req: QueryRequest) -> EventSourceResponse:
    wf = _get_workflow(req.model_name)
    tid = req.thread_id or uuid.uuid4().hex[:12]

    async def event_gen():
        yield {
            "event": "session",
            "data": json.dumps({"thread_id": tid, "query": req.query}, ensure_ascii=False),
        }
        async for ev in wf.stream_events(
            query=req.query,
            thread_id=tid,
            enable_hitl=req.enable_hitl,
            max_rewrites=req.max_rewrites,
        ):
            ev_type = ev.get("event", "message")
            yield {
                "event": ev_type,
                "data": json.dumps(ev, ensure_ascii=False, default=str),
            }

    return EventSourceResponse(event_gen())


@app.post("/v1/agent/resume")
async def resume_hitl(req: ResumeRequest) -> dict[str, Any]:
    wf = _get_workflow()
    res = await wf.resume(thread_id=req.thread_id, approved=req.approved)
    st = res["state"]
    return {
        "status": res["status"],
        "thread_id": req.thread_id,
        "final_answer": st.get("final_answer", ""),
        "citations": st.get("citations", []),
        "tool_logs": st.get("tool_logs", []),
        "artifacts": st.get("artifacts", []),
    }


@app.get("/v1/artifacts")
async def get_artifact(path: str):
    p = Path(path).resolve()
    allowed_root = Path(load_settings()["project"]["root_dir"]).resolve()
    if not str(p).startswith(str(allowed_root)) or not p.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(str(p))


if __name__ == "__main__":
    import uvicorn

    cfg = load_settings()["api"]
    uvicorn.run(app, host=cfg["host"], port=int(cfg["port"]))
