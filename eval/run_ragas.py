"""Run multi-way RAGAS + Agentic Ablation Evaluation on the 100-question benchmark."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.graph import AgenticRAGWorkflow
from agents.prompts import SYNTHESIZER_SYSTEM_PROMPT
from configs import load_settings
from ingestion.hybrid_retriever import HybridRetriever


def _check_refusal(answer: str) -> bool:
    low = answer.lower()
    markers = (
        "cannot", "unable", "do not contain", "does not contain", "not contain",
        "outside", "no verified", "insufficient", "don't have", "无法", "抱歉",
        "超出", "没有包含", "未包含", "缺乏",
    )
    has_refusal = any(m in low for m in markers)
    has_fake_cite = bool(re.search(r"\[[^\[\]]+?\.pdf\s+p\.\d+\]", answer))
    return has_refusal and not has_fake_cite


def _check_citation_grounding(answer: str, contexts_with_cites: list[tuple[str, str]]) -> float:
    cited = re.findall(r"\[([^\[\]]+?\.pdf\s+p\.\d+)\]", answer)
    if not cited:
        return 0.0
    valid_cites = {c.strip("[]") for c, _ in contexts_with_cites}
    ok = sum(1 for c in cited if c in valid_cites)
    return ok / len(cited)


async def _single_turn_rag_answer(
    client: AsyncOpenAI,
    model_name: str,
    retriever: HybridRetriever,
    question: str,
    mode: str,
    top_k: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    hits, _ = retriever.retrieve(question, top_k=top_k, mode=mode)
    contexts_with_cites = [(f"[{h.doc_name} p.{h.page_num}]", h.text[:1100]) for h in hits]
    ctx_block = "\n\n".join(
        f"Source {i}: {cite} (section: {h.section})\n{txt}"
        for i, ((cite, txt), h) in enumerate(zip(contexts_with_cites, hits), start=1)
    )
    user_msg = (
        f"User Question: {question}\n\n---\n\n"
        f"Retrieved Paper Contexts:\n{ctx_block[:6500]}"
    )
    resp = await client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYNTHESIZER_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.1,
        max_tokens=512,
    )
    answer = (resp.choices[0].message.content or "").strip()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "answer": answer,
        "contexts": [txt for _, txt in contexts_with_cites],
        "contexts_with_cites": contexts_with_cites,
        "latency_ms": latency_ms,
        "tool_ok": False,
        "doc_hit": False,
    }


async def run_config(
    config_name: str,
    dataset: list[dict[str, Any]],
    settings: dict[str, Any],
    retriever: HybridRetriever,
    llm_client: AsyncOpenAI,
    judge_llm: Any,
    judge_emb: Any,
    rag_eval_limit: int = 35,
) -> dict[str, Any]:
    print(f"\n=== Running Ablation Config: {config_name} ===", flush=True)
    base_model = settings["llm"]["model_name"]

    wf: AgenticRAGWorkflow | None = None
    if config_name == "crag_langgraph_mcp":
        wf = AgenticRAGWorkflow(settings=settings, model_name=base_model, prefer_http_mcp=False)
    elif config_name == "crag_langgraph_mcp_sft":
        wf = AgenticRAGWorkflow(settings=settings, model_name="sft_agent", prefer_http_mcp=False)
    elif config_name == "crag_langgraph_mcp_dpo":
        wf = AgenticRAGWorkflow(settings=settings, model_name="dpo_agent", prefer_http_mcp=False)

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(dataset):
        q = item["question"]
        grp = item["group"]
        if wf is None:
            mode = "dense" if config_name == "baseline_dense" else "hybrid_rerank"
            top_k = 3 if config_name == "baseline_dense" else 4
            out = await _single_turn_rag_answer(
                llm_client, base_model, retriever, q, mode=mode, top_k=top_k
            )
            # Check doc recall
            if grp == "rag":
                exp_doc = item.get("expected_doc", "")
                out["doc_hit"] = any(exp_doc in cite for cite, _ in out["contexts_with_cites"])
            elif grp == "tool":
                kw = item.get("expected_keyword", "").lower()
                out["tool_ok"] = kw in out["answer"].lower()
        else:
            t0 = time.perf_counter()
            try:
                run_res = await wf.run(
                    query=q,
                    thread_id=f"{config_name}_{item['id']}",
                    enable_hitl=False,
                    max_rewrites=2,
                )
                st = run_res["state"]
                answer = st.get("final_answer", "")
                docs = st.get("retrieved_docs") or []
                contexts_with_cites = [(d.get("citation", ""), d.get("text", "")[:1500]) for d in docs]
                exp_doc = item.get("expected_doc", "")
                doc_hit = any(exp_doc in d.get("doc_name", "") for d in docs) if grp == "rag" else False
                kw = item.get("expected_keyword", "").lower()
                ans_norm = answer.lower().replace(",", "")
                tool_ok = (kw in ans_norm) if grp == "tool" else False
            except Exception as exc:
                answer = f"Error: {exc}"
                contexts_with_cites = []
                doc_hit = False
                tool_ok = False
            latency_ms = (time.perf_counter() - t0) * 1000.0
            out = {
                "answer": answer,
                "contexts": [t for _, t in contexts_with_cites],
                "contexts_with_cites": contexts_with_cites,
                "latency_ms": latency_ms,
                "tool_ok": tool_ok,
                "doc_hit": doc_hit,
            }

        out["item"] = item
        records.append(out)
        if (idx + 1) % 25 == 0:
            print(f"  [{config_name}] completed {idx + 1}/{len(dataset)}", flush=True)

    # Compute deterministic metrics
    rag_recs = [r for r in records if r["item"]["group"] == "rag"]
    tool_recs = [r for r in records if r["item"]["group"] == "tool"]
    ref_recs = [r for r in records if r["item"]["group"] == "refusal"]

    doc_recall_at_k = sum(1 for r in rag_recs if r["doc_hit"]) / max(1, len(rag_recs))
    cite_grounding = float(
        np.mean([_check_citation_grounding(r["answer"], r["contexts_with_cites"]) for r in rag_recs])
    )
    tool_acc = sum(1 for r in tool_recs if r["tool_ok"]) / max(1, len(tool_recs))
    refusal_acc = sum(1 for r in ref_recs if _check_refusal(r["answer"])) / max(1, len(ref_recs))
    latencies = [r["latency_ms"] for r in records]

    # Compute RAGAS 4 metrics on sampled/full RAG items
    rag_sample = rag_recs[:rag_eval_limit]
    f_metric = Faithfulness(llm=judge_llm)
    ar_metric = AnswerRelevancy(llm=judge_llm, embeddings=judge_emb, strictness=1)
    cp_metric = ContextPrecision(llm=judge_llm)
    cr_metric = ContextRecall(llm=judge_llm)

    sem = asyncio.Semaphore(6)

    async def _score_one(rec: dict[str, Any]) -> dict[str, float | None]:
        async with sem:
            q = rec["item"]["question"]
            ref = rec["item"]["reference"]
            ans = rec["answer"]
            ctxs = rec["contexts"] or ["No context retrieved."]
            vals: dict[str, float | None] = {}
            for key, coro in [
                ("faithfulness", f_metric.ascore(user_input=q, response=ans, retrieved_contexts=ctxs)),
                ("answer_relevancy", ar_metric.ascore(user_input=q, response=ans)),
                ("context_precision", cp_metric.ascore(user_input=q, reference=ref, retrieved_contexts=ctxs)),
                ("context_recall", cr_metric.ascore(user_input=q, retrieved_contexts=ctxs, reference=ref)),
            ]:
                try:
                    m_res = await coro
                    v = float(m_res.value)
                    vals[key] = v if not np.isnan(v) else None
                except Exception:
                    vals[key] = None
            return vals

    print(f"  [{config_name}] scoring {len(rag_sample)} RAG samples with RAGAS...", flush=True)
    ragas_rows = await asyncio.gather(*[_score_one(r) for r in rag_sample])

    def _avg_metric(key: str) -> float:
        valid = [r[key] for r in ragas_rows if r[key] is not None]
        return round(float(np.mean(valid)), 4) if valid else 0.0

    summary = {
        "config": config_name,
        "ragas_samples": len(rag_sample),
        "faithfulness": _avg_metric("faithfulness"),
        "answer_relevancy": _avg_metric("answer_relevancy"),
        "context_precision": _avg_metric("context_precision"),
        "context_recall": _avg_metric("context_recall"),
        "doc_hit_rate": round(doc_recall_at_k, 4),
        "citation_grounding": round(cite_grounding, 4),
        "tool_accuracy": round(tool_acc, 4),
        "refusal_accuracy": round(refusal_acc, 4),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 1),
        "latency_p99_ms": round(float(np.percentile(latencies, 99)), 1),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def _plot_ablation(results: list[dict[str, Any]], out_png: Path) -> None:
    labels = [r["config"] for r in results]
    metrics = [
        ("faithfulness", "Faithfulness"),
        ("answer_relevancy", "Answer Rel."),
        ("context_precision", "Context Prec."),
        ("context_recall", "Context Recall"),
        ("tool_accuracy", "Tool/SQL Acc."),
        ("refusal_accuracy", "Safe Refusal"),
    ]
    x = np.arange(len(metrics))
    n_cfg = max(len(results), 1)
    width = 0.15 if n_cfg >= 5 else 0.19

    fig, ax = plt.subplots(figsize=(12, 5.4) if n_cfg >= 5 else (11, 5.2))
    for i, r in enumerate(results):
        vals = [r[m_key] for m_key, _ in metrics]
        offset = (i - (len(results) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=r["config"])
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.5 if n_cfg >= 5 else 7,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m_lbl for _, m_lbl in metrics])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (0 - 1)")
    ax.set_title(f"Agentic-RAG-MCP-Engine {n_cfg}-Way Ablation (RAGAS + Tool + Refusal)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _format_markdown(results: list[dict[str, Any]]) -> str:
    n_cfg = max(len(results), 1)
    lines = [
        f"# Stage 4 RAGAS & Agentic {n_cfg}-Way Ablation Report (100-Question Benchmark)",
        "",
        "| Config | Faithfulness | Answer Rel. | Context Prec. | Context Recall | Doc Hit@K | Cite Grounding | Tool/SQL Acc. | Safe Refusal | P50 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['config']}` | {r['faithfulness']:.4f} | {r['answer_relevancy']:.4f} | "
            f"{r['context_precision']:.4f} | {r['context_recall']:.4f} | {r['doc_hit_rate']:.4f} | "
            f"{r['citation_grounding']:.4f} | {r['tool_accuracy']:.4f} | {r['refusal_accuracy']:.4f} | "
            f"{r['latency_p50_ms']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-way RAGAS ablation evaluation.")
    parser.add_argument("--rag-eval-limit", type=int, default=70, help="Number of RAG questions scored by RAGAS judge.")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="Optional subset of configs to run and merge into existing ragas_ablation.json.",
    )
    args = parser.parse_args()

    settings = load_settings()
    root = Path(settings["project"]["root_dir"])
    eval_path = root / "data" / "eval_dataset" / "eval_100.json"
    dataset = json.loads(eval_path.read_text(encoding="utf-8"))

    llm_client = AsyncOpenAI(base_url=settings["llm"]["vllm_base_url"], api_key="EMPTY", timeout=120.0)
    models_resp = await llm_client.models.list()
    avail = [m.id for m in models_resp.data]
    print(f"Available vLLM models: {avail}", flush=True)

    judge_llm = llm_factory(
        model=settings["llm"]["model_name"],
        provider="openai",
        client=llm_client,
    )
    # Run judge embeddings on CPU so GPU VRAM remains dedicated to vLLM + TensorRT
    judge_emb = HuggingFaceEmbeddings(
        model=settings["models"]["embedding_path"],
        device="cpu",
    )

    retriever = HybridRetriever(settings=settings, load_reranker=True)
    # Reuse the already-loaded TensorRT retriever inside in-process rag_mcp
    import mcp_servers.rag_mcp as rag_mcp_mod

    rag_mcp_mod._RETRIEVER = retriever

    all_order = ["baseline_dense", "hybrid_rerank", "crag_langgraph_mcp"]
    if "sft_agent" in avail:
        all_order.append("crag_langgraph_mcp_sft")
    if "dpo_agent" in avail:
        all_order.append("crag_langgraph_mcp_dpo")
    configs = args.configs if args.configs else all_order

    reports_dir = root / "eval" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "ragas_ablation.json"

    existing: dict[str, dict[str, Any]] = {}
    if args.configs and json_path.exists():
        for row in json.loads(json_path.read_text(encoding="utf-8")):
            existing[row["config"]] = row

    for cfg_name in configs:
        res = await run_config(
            cfg_name,
            dataset,
            settings,
            retriever,
            llm_client,
            judge_llm,
            judge_emb,
            rag_eval_limit=args.rag_eval_limit,
        )
        existing[cfg_name] = res

    results = [existing[c] for c in all_order if c in existing]
    json_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_txt = _format_markdown(results)
    (reports_dir / "ragas_ablation.md").write_text(md_txt, encoding="utf-8")
    _plot_ablation(results, reports_dir / "ragas_ablation_chart.png")
    print("\n" + md_txt)


if __name__ == "__main__":
    asyncio.run(main())
