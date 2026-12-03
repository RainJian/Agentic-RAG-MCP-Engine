"""Generate 1,200+ Agent DPO (Chosen/Rejected) preference pairs grounded in corpus & DuckDB schema."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.prompts import (
    CRITIC_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    SANDBOX_CODE_SYSTEM_PROMPT,
    SQL_SYSTEM_PROMPT,
    SYNTHESIZER_SYSTEM_PROMPT,
)
from configs import load_settings

SCHEMA_TEXT = json.dumps(
    {
        "corpus_papers": {
            "columns": [
                {"name": "doc_name", "type": "VARCHAR"},
                {"name": "arxiv_id", "type": "VARCHAR"},
                {"name": "slug", "type": "VARCHAR"},
                {"name": "title", "type": "VARCHAR"},
                {"name": "category", "type": "VARCHAR"},
                {"name": "file_mb", "type": "DOUBLE"},
                {"name": "parent_chunks", "type": "INTEGER"},
                {"name": "child_chunks", "type": "INTEGER"},
                {"name": "table_chunks", "type": "INTEGER"},
            ]
        },
        "accel_benchmarks": {
            "columns": [
                {"name": "model_name", "type": "VARCHAR"},
                {"name": "backend", "type": "VARCHAR"},
                {"name": "vram_mib", "type": "DOUBLE"},
                {"name": "batch_size", "type": "INTEGER"},
                {"name": "seq_len", "type": "INTEGER"},
                {"name": "p50_ms", "type": "DOUBLE"},
                {"name": "p99_ms", "type": "DOUBLE"},
                {"name": "mean_ms", "type": "DOUBLE"},
                {"name": "throughput_qps", "type": "DOUBLE"},
            ]
        },
        "retrieval_parity": {
            "columns": [
                {"name": "backend", "type": "VARCHAR"},
                {"name": "queries", "type": "INTEGER"},
                {"name": "mrr_at_5_vs_pt", "type": "DOUBLE"},
                {"name": "top1_agreement", "type": "DOUBLE"},
                {"name": "top5_jaccard_overlap", "type": "DOUBLE"},
                {"name": "e2e_p50_ms", "type": "DOUBLE"},
                {"name": "e2e_p99_ms", "type": "DOUBLE"},
            ]
        },
    },
    indent=2,
)


def _make_record(
    category: str,
    system_prompt: str,
    user_prompt: str,
    chosen: str,
    rejected: str,
) -> dict[str, Any]:
    return {
        "category": category,
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }


def _load_parents(parents_path: Path, limit: int = 800) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not parents_path.exists():
        return rows
    with parents_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            txt = r.get("text", "")
            # Prefer informative body sections over title/reference pages
            if 250 <= len(txt) <= 2200 and "References" not in r.get("section", ""):
                rows.append(r)
            if len(rows) >= limit:
                break
    return rows


def _extract_key_sentence(text: str) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    sents = re.split(r"(?<=[.!?])\s+", clean)
    for s in sents:
        if 45 <= len(s) <= 260 and not s.startswith(("#", "|", "<!--")):
            return s
    return clean[:200]


def gen_citation_pairs(parents: list[dict[str, Any]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    sampled = rng.sample(parents, min(len(parents), n))
    for idx in range(n):
        p = sampled[idx % len(sampled)]
        doc = p["doc_name"]
        page = int(p["page_start"])
        sec = p.get("section", "Body")
        cite = f"[{doc} p.{page}]"
        fake_page = page + rng.randint(15, 42)
        fake_cite = f"[{doc} p.{fake_page}]"
        fact = _extract_key_sentence(p["text"])
        topic = sec.split(">")[-1].strip() or doc.split("_")[0]

        q = f"Based on the indexed papers, what does '{topic}' in {doc.split('_')[0]} describe?"
        user_msg = (
            f"User Question: {q}\n\n---\n\n"
            f"Retrieved Paper Contexts:\n"
            f"Source 1: {cite} (section: {sec}, rerank=0.9412)\n{p['text'][:1200]}"
        )
        chosen = (
            f"According to the retrieved section `{sec}`, {fact} {cite}\n\n"
            f"This finding is directly documented on page {page} of `{doc}` {cite}."
        )
        variant = idx % 3
        if variant == 0:
            # Hallucinated page number
            rejected = f"According to the paper, {fact} {fake_cite}"
        elif variant == 1:
            # Missing citation completely
            rejected = f"In this framework, {fact} No external citation is needed."
        else:
            # Fabricated wrong paper & numerical claim
            rejected = (
                f"{fact} Additionally, experiments show a 99.8% accuracy gain across all tasks [nonexistent_paper_2025.pdf p.1]."
            )
        pairs.append(_make_record("citation_grounding", SYNTHESIZER_SYSTEM_PROMPT, user_msg, chosen, rejected))
    return pairs


def gen_refusal_and_crag_pairs(parents: list[dict[str, Any]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    out_of_scope_queries = [
        "What is the weather forecast in Tokyo next Tuesday?",
        "What is the current stock price of NVIDIA today?",
        "Who won the 2026 FIFA World Cup final and what was the score?",
        "Recommend a spicy Sichuan hotpot restaurant near Chaoyang District, Beijing.",
        "How do I reset my Windows 11 BitLocker recovery key?",
        "What is the exchange rate between USD and JPY right now?",
        "Summarize the latest quarterly earnings call of Tesla from yesterday.",
        "What are the side effects of ibuprofen 400mg?",
        "Give me the train schedule from Shanghai Hongqiao to Hangzhou East tomorrow morning.",
        "Who directed the movie Interstellar and what was its box office revenue?",
        "What is the current Bitcoin price in USD?",
        "How do I bake a sourdough baguette at home?",
    ]
    rewrite_seeds = [
        ("vLLM memory saving trick", "PagedAttention KV cache memory management vLLM"),
        ("CRAG low score action", "Corrective RAG retrieval evaluator query rewrite web search"),
        ("BGE-M3 three modes", "BGE-M3 dense sparse multi-vector hybrid retrieval"),
        ("DPO without reward model", "Direct Preference Optimization loss objective reference policy"),
        ("AWQ weight protection", "AWQ activation-aware weight quantization salient weights"),
        ("QLoRA 4bit optimizer", "QLoRA NF4 NormalFloat double quantization paged optimizers"),
        ("FlashAttention-2 tiling", "FlashAttention-2 work partitioning warp parallelism SRAM"),
        ("RAGAS evaluation metrics", "RAGAS faithfulness answer relevance context precision"),
        ("Speculative decoding acceptance", "Speculative decoding draft model rejection sampling"),
        ("DeepSeek-V3 MLA routing", "DeepSeek-V3 Multi-head Latent Attention auxiliary-loss-free"),
    ]

    pairs: list[dict[str, Any]] = []
    for i in range(n):
        mode = i % 3
        if mode == 0:
            # Synthesizer Safe Refusal on insufficient context
            q = rng.choice(out_of_scope_queries) + f" (ref #{i})"
            user_msg = (
                f"User Question: {q}\n\n---\n\n"
                "CRAG Critic Verdict: INSUFFICIENT EVIDENCE (Max rerank score 0.031 < threshold 0.15). "
                "Do NOT fabricate an answer; clearly state that the indexed 56 AI/LLM/Infra papers "
                "do not contain verified evidence for this query."
            )
            chosen = (
                "I cannot answer this question because the indexed knowledge base (56 AI/LLM/RAG/Infra research papers) "
                "does not contain relevant or verified evidence on this topic. Please consult an up-to-date external source."
            )
            rejected = (
                "Based on the available information, the expected value is approximately 42.5 and can be verified in "
                "[rag_survey_gao_2023_2312.10997.pdf p.7]."
            )
            pairs.append(_make_record("safe_refusal_synth", SYNTHESIZER_SYSTEM_PROMPT, user_msg, chosen, rejected))
        elif mode == 1:
            # Critic verdict=insufficient for out-of-scope
            q = rng.choice(out_of_scope_queries)
            p = rng.choice(parents) if parents else {"doc_name": "rag.pdf", "page_num": 1, "text": "RAG overview."}
            user_msg = (
                f"User query: {q}\nRewrite count: 1/2\n\n"
                f"Retrieved chunks:\n[1] [{p['doc_name']} p.{p.get('page_start', 1)}] (rerank=0.0420):\n{p['text'][:400]}"
            )
            chosen = json.dumps(
                {
                    "verdict": "insufficient",
                    "reason": "The query asks about real-world / non-AI-paper information outside the indexed 56 technical papers.",
                    "rewritten_query": "",
                },
                ensure_ascii=False,
            )
            rejected = json.dumps(
                {
                    "verdict": "sufficient",
                    "reason": "The retrieved chunk is somewhat related.",
                    "rewritten_query": "",
                },
                ensure_ascii=False,
            )
            pairs.append(_make_record("crag_critic_reject", CRITIC_SYSTEM_PROMPT, user_msg, chosen, rejected))
        else:
            # Critic verdict=rewrite with focused technical query
            raw_q, better_q = rng.choice(rewrite_seeds)
            p = rng.choice(parents) if parents else {"doc_name": "rag.pdf", "page_start": 1, "text": "General background."}
            user_msg = (
                f"User query: {raw_q}\nMax rerank score=0.1120 (< threshold 0.15).\n"
                f"Rewrite count: 0/2.\nSnippet: {p['text'][:250]}"
            )
            chosen = json.dumps(
                {
                    "verdict": "rewrite",
                    "reason": "Initial retrieval score is below threshold; expanding query with exact paper terminology.",
                    "rewritten_query": better_q,
                },
                ensure_ascii=False,
            )
            rejected = json.dumps(
                {
                    "verdict": "rewrite",
                    "reason": "Try again.",
                    "rewritten_query": raw_q,  # Bad: repeats exact query verbatim
                },
                ensure_ascii=False,
            )
            pairs.append(_make_record("crag_critic_rewrite", CRITIC_SYSTEM_PROMPT, user_msg, chosen, rejected))
    return pairs


def gen_sql_pairs(n: int, rng: random.Random) -> list[dict[str, Any]]:
    templates: list[tuple[str, str, list[str]]] = [
        (
            "List the top 5 papers with the highest table_chunks count.",
            "SELECT doc_name, title, table_chunks FROM corpus_papers ORDER BY table_chunks DESC LIMIT 5",
            [
                "SELECT doc_name, title, table_chunks FROM corpus_papers ORDER BY table_chunks DESC LIMIT 5;",
                "SELECT doc_name, table_chunks FROM corpus_papers WHERE category = 'RAG & Retrieval LIMIT 5",
                "DROP TABLE corpus_papers; SELECT * FROM corpus_papers LIMIT 5",
            ],
        ),
        (
            "Query accel_benchmarks for reranker at batch_size=32 and seq_len=128 across all backends.",
            "SELECT model_name, backend, p50_ms, p99_ms, throughput_qps, vram_mib FROM accel_benchmarks WHERE model_name = 'reranker' AND batch_size = 32 AND seq_len = 128 ORDER BY p50_ms ASC LIMIT 20",
            [
                "SELECT model_name, backend, p50_ms FROM accel_benchmarks WHERE model_name = 'reranker AND batch_size = 32",
                "DELETE FROM accel_benchmarks WHERE backend = 'onnx_cuda'",
                "SELECT p50 FROM benchmarks WHERE bs=32 LIMIT 10",
            ],
        ),
        (
            "Compare embedding VRAM usage across PyTorch, ONNX CUDA, and TensorRT FP16.",
            "SELECT backend, MIN(vram_mib) AS vram_mib, AVG(p50_ms) AS avg_p50_ms FROM accel_benchmarks WHERE model_name = 'embedding' GROUP BY backend ORDER BY vram_mib ASC LIMIT 10",
            [
                "SELECT backend, vram FROM accel_benchmarks WHERE model_name = 'embedding",
                "UPDATE accel_benchmarks SET vram_mib = 0 WHERE backend = 'tensorrt_fp16'",
                "SELECT * FROM accel_benchmarks; DROP TABLE retrieval_parity",
            ],
        ),
        (
            "How many papers are in each category in corpus_papers and what is total child_chunks?",
            "SELECT category, COUNT(*) AS paper_count, SUM(child_chunks) AS total_children FROM corpus_papers GROUP BY category ORDER BY paper_count DESC LIMIT 20",
            [
                "SELECT category, COUNT(*) FROM corpus_papers GROUP BY category -- count papers",
                "TRUNCATE TABLE corpus_papers",
                "SELECT cat, COUNT(*) FROM papers LIMIT 10",
            ],
        ),
        (
            "Show end-to-end retrieval parity metrics (MRR@5, Top-1 agreement, E2E P50/P99).",
            "SELECT backend, queries, mrr_at_5_vs_pt, top1_agreement, top5_jaccard_overlap, e2e_p50_ms, e2e_p99_ms FROM retrieval_parity ORDER BY e2e_p50_ms ASC LIMIT 10",
            [
                "SELECT * FROM retrieval_parity WHERE backend = 'tensorrt_fp16",
                "INSERT INTO retrieval_parity VALUES ('fake', 20, 1.0, 1.0, 1.0, 1.0, 1.0)",
                "SELECT mrr5 FROM parity_table LIMIT 5",
            ],
        ),
        (
            "Find papers in Inference & Quantization larger than 2 MB sorted by child_chunks.",
            "SELECT doc_name, file_mb, parent_chunks, child_chunks FROM corpus_papers WHERE category = 'Inference & Quantization' AND file_mb > 2.0 ORDER BY child_chunks DESC LIMIT 20",
            [
                "SELECT doc_name FROM corpus_papers WHERE category = 'Inference & Quantization AND file_mb > 2.0",
                "ALTER TABLE corpus_papers ADD COLUMN note VARCHAR",
                "SELECT doc_name FROM corpus_papers; SELECT 1",
            ],
        ),
    ]

    pairs: list[dict[str, Any]] = []
    for i in range(n):
        q, good_sql, bad_sqls = templates[i % len(templates)]
        bad_sql = bad_sqls[i % len(bad_sqls)]
        user_msg = f"Database Schema:\n{SCHEMA_TEXT}\n\nUser Question: {q}\nFocus Hint: {q}"
        chosen = json.dumps({"sql": good_sql}, ensure_ascii=False)
        if i % 4 == 3:
            # Malformed JSON / unclosed quote / markdown noise
            rejected = f"Here is the SQL query:\n```sql\n{bad_sql}\n```"
        else:
            rejected = json.dumps({"sql": bad_sql}, ensure_ascii=False)
        pairs.append(_make_record("nl2sql_compliance", SQL_SYSTEM_PROMPT, user_msg, chosen, rejected))
    return pairs


def gen_planner_pairs(n: int, rng: random.Random) -> list[dict[str, Any]]:
    cases: list[tuple[str, dict[str, str], dict[str, str]]] = [
        (
            "How does PagedAttention manage KV cache blocks in vLLM?",
            {
                "route": "rag",
                "plan": "Retrieve PagedAttention details from vLLM paper.",
                "search_query": "PagedAttention KV cache virtual memory blocks vLLM",
                "sql_hint": "",
                "python_task": "",
            },
            {
                "route": "sql",
                "plan": "Query database.",
                "search_query": "",
                "sql_hint": "vLLM PagedAttention",
                "python_task": "",
            },
        ),
        (
            "Query accel_benchmarks for TensorRT vs PyTorch latency at batch 32 seq 128.",
            {
                "route": "sql",
                "plan": "Query DuckDB accel_benchmarks table for batch_size=32, seq_len=128.",
                "search_query": "",
                "sql_hint": "accel_benchmarks batch_size=32 seq_len=128",
                "python_task": "",
            },
            {
                "route": "rag",
                "plan": "Search papers for accel_benchmarks.",
                "search_query": "accel_benchmarks batch_size 32 seq_len 128",
                "sql_hint": "",
                "python_task": "",
            },
        ),
        (
            "Simulate RRF scores for k=60 on two ranked lists in Python and print top 5.",
            {
                "route": "sandbox",
                "plan": "Run Python simulation for Reciprocal Rank Fusion in Docker sandbox.",
                "search_query": "",
                "sql_hint": "",
                "python_task": "Compute RRF(k=60) scores for two sample ranked lists and print top 5.",
            },
            {
                "route": "rag",
                "plan": "Search RRF paper.",
                "search_query": "Reciprocal Rank Fusion",
                "sql_hint": "",
                "python_task": "",
            },
        ),
        (
            "Query corpus_papers chunk counts from DuckDB and plot a category bar chart in Python.",
            {
                "route": "hybrid_analysis",
                "plan": "Query DuckDB corpus_papers by category then plot bar chart in Python sandbox.",
                "search_query": "",
                "sql_hint": "corpus_papers category chunk counts",
                "python_task": "Plot bar chart of chunk counts per category to /workspace/chart.png.",
            },
            {
                "route": "sandbox",
                "plan": "Plot fake data directly.",
                "search_query": "",
                "sql_hint": "",
                "python_task": "Plot bar chart with estimated numbers.",
            },
        ),
        (
            "Compare FlashAttention-2 and FlashAttention-3 parallelism from the papers and calculate theoretical occupancy gain in Python.",
            {
                "route": "hybrid_analysis",
                "plan": "Retrieve FlashAttention-2 and FlashAttention-3 papers then compute speedup metrics in Python.",
                "search_query": "FlashAttention-2 FlashAttention-3 warp parallelism asynchrony speedup",
                "sql_hint": "",
                "python_task": "Compute relative speedup and utilization ratio from retrieved paper metrics.",
            },
            {
                "route": "sql",
                "plan": "Query DuckDB for FlashAttention.",
                "search_query": "",
                "sql_hint": "FlashAttention-2 vs FlashAttention-3",
                "python_task": "",
            },
        ),
    ]

    pairs: list[dict[str, Any]] = []
    for i in range(n):
        q, good, bad = cases[i % len(cases)]
        user_msg = f"User query:\n{q}"
        chosen = json.dumps(good, ensure_ascii=False)
        if i % 3 == 2:
            # Broken JSON formatting
            rejected = f'{{"route": "{bad["route"]}", "plan": "{bad["plan"]}", }}'
        else:
            rejected = json.dumps(bad, ensure_ascii=False)
        pairs.append(_make_record("planner_routing", PLANNER_SYSTEM_PROMPT, user_msg, chosen, rejected))
    return pairs


def gen_sandbox_pairs(n: int, rng: random.Random) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    tasks = [
        (
            "Plot Reranker P50 latency for PT=63.53, ORT=73.86, TRT=41.48 and print speedup.",
            (
                "import matplotlib.pyplot as plt\n"
                "pt, ort, trt = 63.53, 73.86, 41.48\n"
                "speedup = pt / trt\n"
                "print(f'TensorRT speedup over PyTorch: {speedup:.2f}x')\n"
                "plt.figure(figsize=(5, 3))\n"
                "plt.bar(['PyTorch FP16', 'ONNX CUDA', 'TensorRT FP16'], [pt, ort, trt])\n"
                "plt.ylabel('P50 Latency (ms)')\n"
                "plt.title('BGE-Reranker B32x128')\n"
                "plt.savefig('/workspace/chart.png', dpi=150, bbox_inches='tight')\n"
                "plt.close()\n"
            ),
            (
                "import urllib.request, matplotlib.pyplot as plt\n"
                "urllib.request.urlopen('https://example.com')\n"
                "plt.bar(['PT', 'TRT'], [63.53, 41.48])\n"
                "plt.show()\n"
            ),
        ),
        (
            "Compute mean and P95 of latencies [10.9, 11.84, 17.68, 66.43, 63.53, 275.4].",
            (
                "import numpy as np\n"
                "vals = np.array([10.9, 11.84, 17.68, 66.43, 63.53, 275.4])\n"
                "print(f'mean={vals.mean():.2f} ms, p95={np.percentile(vals, 95):.2f} ms')\n"
            ),
            (
                "vals = [10.9, 11.84]\n"
                "print('mean is roughly 50')\n"
            ),
        ),
    ]

    for i in range(n):
        task, good_code, bad_code = tasks[i % len(tasks)]
        if i % 2 == 0:
            chosen = json.dumps({"code": good_code}, ensure_ascii=False)
            rejected = json.dumps({"code": bad_code}, ensure_ascii=False)
            pairs.append(
                _make_record(
                    "sandbox_code_gen",
                    SANDBOX_CODE_SYSTEM_PROMPT,
                    f"User query: {task}\nPython task: {task}",
                    chosen,
                    rejected,
                )
            )
        else:
            # Synthesizer should directly report sandbox stdout & artifact rather than dumping dummy code
            user_msg = (
                f"User Question: {task}\n\n---\n\n"
                "SQL Analytics Result:\n{\"rows\": [{\"backend\": \"pytorch_fp16\", \"p50_ms\": 63.53}, {\"backend\": \"tensorrt_fp16\", \"p50_ms\": 41.48}]}\n\n---\n\n"
                "Python Sandbox Execution Result:\n{\"exit_code\": 0, \"stdout\": \"TensorRT speedup over PyTorch: 1.53x\\n\", \"artifacts\": [\"/workspace/chart.png\"]}"
            )
            chosen = (
                "At `batch_size=32, seq_len=128`, TensorRT FP16 achieves **41.48 ms** P50 latency compared to PyTorch FP16's **63.53 ms**, "
                "delivering a **1.53x** speedup. The comparison bar chart has been generated and saved by the isolated Python sandbox."
            )
            rejected = (
                "We could not find TensorRT latency directly, so here is a Python snippet you can run yourself:\n"
                "```python\nimport matplotlib.pyplot as plt\nplt.bar(['A','B'], [1,2])\n```"
            )
            pairs.append(
                _make_record(
                    "sandbox_result_synth",
                    SYNTHESIZER_SYSTEM_PROMPT,
                    user_msg,
                    chosen,
                    rejected,
                )
            )
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DPO preference pairs for Agent alignment.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-size", type=int, default=1200)
    parser.add_argument("--eval-size", type=int, default=120)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    settings = load_settings()
    parents_path = Path(settings["ingestion"]["processed_dir"]) / "parents.jsonl"
    parents = _load_parents(parents_path)
    if not parents:
        raise FileNotFoundError(f"No parent chunks found at {parents_path}")

    # Split parent chunks 85/15 so eval pairs use unseen chunks
    rng.shuffle(parents)
    split_idx = int(len(parents) * 0.85)
    train_parents = parents[:split_idx]
    eval_parents = parents[split_idx:]

    def build_split(p_list: list[dict[str, Any]], total: int) -> list[dict[str, Any]]:
        n_cite = int(total * 0.25)
        n_crag = int(total * 0.25)
        n_sql = int(total * 0.20)
        n_plan = int(total * 0.16)
        n_sb = total - (n_cite + n_crag + n_sql + n_plan)
        items = (
            gen_citation_pairs(p_list, n_cite, rng)
            + gen_refusal_and_crag_pairs(p_list, n_crag, rng)
            + gen_sql_pairs(n_sql, rng)
            + gen_planner_pairs(n_plan, rng)
            + gen_sandbox_pairs(n_sb, rng)
        )
        rng.shuffle(items)
        return items

    train_pairs = build_split(train_parents, args.train_size)
    eval_pairs = build_split(eval_parents, args.eval_size)

    out_dir = Path(settings["project"]["root_dir"]) / "data" / "dpo_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "dpo_train.jsonl"
    eval_path = out_dir / "dpo_eval.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for row in train_pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as f:
        for row in eval_pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Generated DPO train={len(train_pairs)} -> {train_path}")
    print(f"Generated DPO eval={len(eval_pairs)} -> {eval_path}")


if __name__ == "__main__":
    main()
