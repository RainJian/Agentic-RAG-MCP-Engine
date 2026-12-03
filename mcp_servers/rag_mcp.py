"""FastMCP Server 1: Hybrid RAG Retriever (Qdrant Dense+Sparse RRF + TensorRT Reranker)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings
from ingestion.hybrid_retriever import HybridRetriever

mcp = FastMCP("rag-retriever-mcp")
_RETRIEVER: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = HybridRetriever(load_reranker=True)
    return _RETRIEVER


@mcp.tool()
def search_knowledge_base(
    query: str,
    top_k: int = 5,
    filter_doc: str | None = None,
    mode: str = "hybrid_rerank",
) -> dict[str, Any]:
    """Search the 56-paper AI/LLM/Infra knowledge base via Qdrant Hybrid RRF + TensorRT rerank.

    Args:
        query: Search query string.
        top_k: Number of parent chunks to return (1-10).
        filter_doc: Optional filename substring to restrict search to a specific PDF.
        mode: Retrieval mode ('hybrid_rerank', 'hybrid', or 'dense').
    """
    top_k = max(1, min(int(top_k), 10))
    if mode not in ("hybrid_rerank", "hybrid", "dense"):
        mode = "hybrid_rerank"

    retriever = get_retriever()
    hits, timings = retriever.retrieve(
        query=query,
        top_k=top_k,
        filter_doc=filter_doc or None,
        mode=mode,
    )
    formatted_hits = []
    for idx, h in enumerate(hits, start=1):
        formatted_hits.append(
            {
                "rank": idx,
                "parent_id": h.parent_id,
                "doc_name": h.doc_name,
                "page_num": h.page_num,
                "page_range": f"{h.page_start}-{h.page_end}"
                if h.page_start != h.page_end
                else str(h.page_num),
                "section": h.section,
                "citation": f"[{h.doc_name} p.{h.page_num}]",
                "rrf_score": round(h.rrf_score, 4),
                "rerank_score": round(h.rerank_score, 4)
                if h.rerank_score is not None
                else None,
                "has_table": h.has_table,
                "text": h.text,
            }
        )

    return {
        "query": query,
        "backend": retriever.settings["models"].get("accel_backend", "pytorch"),
        "mode": mode,
        "timings": timings,
        "hits": formatted_hits,
    }


@mcp.tool()
def list_indexed_documents(keyword: str | None = None) -> dict[str, Any]:
    """List PDF documents indexed in the knowledge base, optionally filtered by keyword."""
    settings = load_settings()
    manifest_path = Path(settings["ingestion"]["raw_docs_dir"]) / "corpus_manifest.json"
    if not manifest_path.exists():
        return {"count": 0, "documents": []}
    docs = json.loads(manifest_path.read_text(encoding="utf-8"))
    if keyword:
        kw = keyword.lower()
        docs = [
            d
            for d in docs
            if kw in d.get("file", "").lower() or kw in d.get("title", "").lower()
        ]
    return {
        "count": len(docs),
        "documents": [
            {"file": d["file"], "title": d["title"], "arxiv_id": d["arxiv_id"]}
            for d in docs[:30]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run rag-retriever-mcp FastMCP server.")
    parser.add_argument(
        "--transport",
        default="streamable-http",
        choices=["stdio", "streamable-http", "sse"],
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8101)
    args = parser.parse_args()

    # Pre-warm TensorRT models before serving requests
    if args.transport != "stdio":
        get_retriever()
        mcp.run(transport=args.transport, host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
