"""Download 50+ real AI/LLM/RAG/Infra technical papers (PDF) from arXiv into data/raw_docs."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings

# 56 high-signal AI / LLM / RAG / Agent / Infra papers on arXiv
ARXIV_PAPERS: list[tuple[str, str, str]] = [
    # RAG & Retrieval
    ("2005.11401", "rag_lewis_2020", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"),
    ("2312.10997", "rag_survey_gao_2023", "Retrieval-Augmented Generation for Large Language Models: A Survey"),
    ("2401.15884", "crag_yan_2024", "Corrective Retrieval Augmented Generation"),
    ("2310.11511", "self_rag_asai_2023", "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection"),
    ("2212.10496", "hyde_gao_2022", "Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)"),
    ("2402.03216", "bge_m3_chen_2024", "BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings"),
    ("2404.16130", "graphrag_edge_2024", "From Local to Global: A Graph RAG Approach to Query-Focused Summarization"),
    ("2401.18059", "raptor_sarthi_2024", "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval"),
    ("2309.01431", "ragas_es_2023", "RAGAS: Automated Evaluation of Retrieval Augmented Generation"),
    ("2403.10131", "colbert_v2_rerank", "RankRAG: Unifying Context Ranking with Retrieval-Augmented Generation"),
    ("2112.01488", "colbertv2_santhanam_2021", "ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction"),
    ("2305.06983", "flare_jiang_2023", "Active Retrieval Augmented Generation (FLARE)"),
    ("2407.01219", "hybrid_rag_sarmah_2024", "HybridRAG: Integrating Knowledge Graphs and Vector Retrieval Augmented Generation"),
    ("2406.15319", "long_rag_jiang_2024", "LongRAG: Enhancing Retrieval-Augmented Generation with Long-context LLMs"),
    ("2310.06839", "bm25_dense_rrf_study", "In-Context Retrieval-Augmented Language Models"),
    # Agents & Tool Calling
    ("2210.03629", "react_yao_2022", "ReAct: Synergizing Reasoning and Acting in Language Models"),
    ("2302.04761", "toolformer_schick_2023", "Toolformer: Language Models Can Teach Themselves to Use Tools"),
    ("2303.11366", "reflexion_shinn_2023", "Reflexion: Language Agents with Verbal Reinforcement Learning"),
    ("2305.10601", "tot_yao_2023", "Tree of Thoughts: Deliberate Problem Solving with Large Language Models"),
    ("2308.08155", "autogen_wu_2023", "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation"),
    ("2308.00352", "metagpt_hong_2023", "MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework"),
    ("2402.01680", "gorilla_patil_2023", "Gorilla: Large Language Model Connected with Massive APIs"),
    ("2310.08560", "memgpt_packer_2023", "MemGPT: Towards LLMs as Operating Systems"),
    ("2406.04692", "swe_agent_yang_2024", "SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering"),
    ("2404.11584", "osworld_xie_2024", "OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks"),
    ("2401.13649", "critique_llm_agents", "CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing"),
    ("2312.17025", "llm_compiler_kim_2023", "An LLM Compiler for Parallel Function Calling"),
    ("2405.14831", "agent_survey_wang_2024", "A Survey on Large Language Model based Autonomous Agents"),
    # Inference, Quantization & Infra
    ("2309.06180", "vllm_pagedattention_kwon_2023", "Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)"),
    ("2306.00978", "awq_lin_2023", "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration"),
    ("2211.17192", "speculative_decoding_leviathan_2022", "Fast Inference from Transformers via Speculative Decoding"),
    ("2307.08691", "flashattention2_dao_2023", "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"),
    ("2407.08608", "flashattention3_shah_2024", "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"),
    ("2205.14135", "flashattention_dao_2022", "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"),
    ("2210.17323", "gptq_frantar_2022", "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"),
    ("2211.10438", "smoothquant_xiao_2022", "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models"),
    ("2312.00752", "mamba_gu_2023", "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"),
    ("2401.08671", "medusa_cai_2024", "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads"),
    ("2401.15077", "sarathi_serve_agrawal_2024", "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve"),
    ("2403.02310", "eagle_li_2024", "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty"),
    ("2305.13245", "gqa_ainslie_2023", "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"),
    ("2309.17453", "streamingllm_xiao_2023", "Efficient Streaming Language Models with Attention Sinks"),
    # Alignment, LoRA & LLM Foundations
    ("2305.18290", "dpo_rafailov_2023", "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"),
    ("2106.09685", "lora_hu_2021", "LoRA: Low-Rank Adaptation of Large Language Models"),
    ("2305.14314", "qlora_dettmers_2023", "QLoRA: Efficient Finetuning of Quantized LLMs"),
    ("2402.01306", "kto_ethayarajh_2024", "KTO: Model Alignment as Prospect Theoretic Optimization"),
    ("2403.07691", "orpo_hong_2024", "ORPO: Monolithic Preference Optimization without Reference Model"),
    ("2405.14734", "simpo_meng_2024", "SimPO: Simple Preference Optimization with a Reference-Free Reward"),
    ("2407.10671", "qwen2_technical_report", "Qwen2 Technical Report"),
    ("2412.15115", "qwen25_technical_report", "Qwen2.5 Technical Report"),
    ("2407.21783", "llama3_herd_2024", "The Llama 3 Herd of Models"),
    ("2412.19437", "deepseek_v3_2024", "DeepSeek-V3 Technical Report"),
    ("2405.04434", "deepseek_v2_2024", "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"),
    ("2307.09288", "llama2_touvron_2023", "Llama 2: Open Foundation and Fine-Tuned Chat Models"),
    ("2404.14219", "phi3_technical_report", "Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone"),
    ("2312.11805", "gemini_team_2023", "Gemini: A Family of Highly Capable Multimodal Models"),
]


def download_one(
    arxiv_id: str,
    slug: str,
    title: str,
    out_dir: Path,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Download a single arXiv PDF if missing or invalid."""
    dest = out_dir / f"{slug}_{arxiv_id}.pdf"
    if dest.exists() and dest.stat().st_size > 10_000:
        with dest.open("rb") as f:
            if f.read(5) == b"%PDF-":
                return {
                    "arxiv_id": arxiv_id,
                    "slug": slug,
                    "title": title,
                    "file": dest.name,
                    "bytes": dest.stat().st_size,
                    "status": "cached",
                }

    urls = [
        f"https://arxiv.org/pdf/{arxiv_id}.pdf",
        f"https://export.arxiv.org/pdf/{arxiv_id}.pdf",
    ]
    headers = {
        "User-Agent": "Agentic-RAG-MCP-Engine/0.1 (research-corpus-builder)"
    }
    last_err = ""
    for url in urls:
        for attempt in range(2):
            try:
                with httpx.Client(
                    follow_redirects=True, timeout=timeout, headers=headers
                ) as client:
                    resp = client.get(url)
                    if resp.status_code == 200 and resp.content.startswith(b"%PDF-"):
                        dest.write_bytes(resp.content)
                        return {
                            "arxiv_id": arxiv_id,
                            "slug": slug,
                            "title": title,
                            "file": dest.name,
                            "bytes": len(resp.content),
                            "status": "downloaded",
                        }
                    last_err = f"HTTP {resp.status_code} (len={len(resp.content)})"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(1.0 + attempt)

    return {
        "arxiv_id": arxiv_id,
        "slug": slug,
        "title": title,
        "file": dest.name,
        "bytes": 0,
        "status": f"failed: {last_err}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch arXiv PDFs into data/raw_docs.")
    parser.add_argument("--limit", type=int, default=len(ARXIV_PAPERS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    settings = load_settings()
    out_dir = Path(settings["ingestion"]["raw_docs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = ARXIV_PAPERS[: args.limit]
    results: list[dict[str, Any]] = []
    print(f"Fetching {len(targets)} arXiv PDFs into {out_dir} (workers={args.workers})...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(download_one, aid, slug, title, out_dir)
            for aid, slug, title in targets
        ]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            tag = res["status"]
            size_mb = res["bytes"] / (1024 * 1024)
            print(f"[{tag}] {res['file']} ({size_mb:.2f} MB)")

    ok_count = sum(1 for r in results if r["status"] in ("cached", "downloaded"))
    manifest_path = out_dir / "corpus_manifest.json"
    manifest_path.write_text(
        json.dumps(sorted(results, key=lambda x: x["file"]), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nDone: {ok_count}/{len(targets)} PDFs ready. Manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
