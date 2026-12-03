"""Quick verification script comparing Dense vs Hybrid RRF vs Hybrid+Rerank retrieval."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.hybrid_retriever import HybridRetriever


SAMPLE_QUERIES = [
    "How does PagedAttention in vLLM reduce KV cache memory waste?",
    "What is Corrective RAG (CRAG) and how does it handle low-relevance retrieved documents?",
    "How does BGE-M3 unify dense retrieval, lexical sparse retrieval, and multi-vector retrieval?",
    "What is the DPO loss objective and why does it avoid training an explicit reward model?",
]


def main() -> None:
    retriever = HybridRetriever(load_reranker=True)
    for q in SAMPLE_QUERIES:
        print("=" * 90)
        print(f"Query: {q}")
        for mode in ("dense", "hybrid", "hybrid_rerank"):
            hits, timings = retriever.retrieve(q, top_k=3, mode=mode)
            print(f"\n--- Mode: {mode} | timings={timings} ---")
            for rank, h in enumerate(hits, start=1):
                snippet = h.text.replace("\n", " ")[:180]
                print(
                    f"  [{rank}] {h.doc_name} (p.{h.page_num}, sec='{h.section[:40]}') "
                    f"rrf={h.rrf_score:.4f} rerank={h.rerank_score} | {snippet}..."
                )


if __name__ == "__main__":
    main()
