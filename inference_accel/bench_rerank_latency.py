"""Benchmark PyTorch FP16 vs ONNX Runtime CUDA vs TensorRT FP16 on BGE-M3 & BGE-Reranker-v2-m3."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings
from inference_accel.backends import AcceleratedBgeM3Encoder, AcceleratedBgeReranker
from ingestion.hybrid_retriever import BgeM3Encoder, BgeReranker, HybridRetriever

EVAL_QUERIES = [
    "How does PagedAttention in vLLM eliminate KV cache fragmentation?",
    "What is Corrective RAG (CRAG) and when does it trigger web search or query rewriting?",
    "How does BGE-M3 combine dense, sparse lexical, and multi-vector retrieval?",
    "How does Direct Preference Optimization (DPO) derive its loss without an explicit reward model?",
    "How does AWQ identify salient weights using activation magnitudes?",
    "What is QLoRA 4-bit NormalFloat quantization and paged optimizers?",
    "How does FlashAttention-2 improve work partitioning across thread blocks?",
    "How does Speculative Decoding guarantee identical output distribution to the target model?",
    "What is Reciprocal Rank Fusion (RRF) and how does it merge ranked lists?",
    "How does ReAct interleave reasoning traces with tool actions?",
    "What is Self-RAG reflection tokens ISREL, ISSUP, and ISUSE?",
    "How does GraphRAG build community summaries for global sensemaking?",
    "What metrics does RAGAS use to evaluate retrieval-augmented generation without ground truth?",
    "How does SmoothQuant migrate quantization difficulty from activations to weights?",
    "How does Grouped-Query Attention (GQA) trade off memory bandwidth and quality?",
    "What is StreamingLLM attention sink mechanism for infinite context?",
    "How does Toolformer self-supervise API call insertion?",
    "How does Qwen2.5 improve coding and math reasoning compared to Qwen2?",
    "What is DeepSeek-V3 Multi-head Latent Attention (MLA) and auxiliary-loss-free load balancing?",
    "How does SimPO eliminate the reference model in preference optimization?",
]


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _vram_used_mib() -> float:
    free_b, total_b = torch.cuda.mem_get_info()
    return round((total_b - free_b) / (1024 * 1024), 1)


def _measure_grid(
    fn: Callable[[torch.Tensor, torch.Tensor], Any],
    batch_sizes: list[int],
    seq_lens: list[int],
    warmup: int = 8,
    iters: int = 30,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bs in batch_sizes:
        for sl in seq_lens:
            input_ids = torch.randint(10, 50000, (bs, sl), dtype=torch.int64, device="cuda")
            attention_mask = torch.ones((bs, sl), dtype=torch.int64, device="cuda")

            for _ in range(warmup):
                fn(input_ids, attention_mask)
            torch.cuda.synchronize()

            lat_ms: list[float] = []
            for _ in range(iters):
                t0 = time.perf_counter()
                fn(input_ids, attention_mask)
                torch.cuda.synchronize()
                lat_ms.append((time.perf_counter() - t0) * 1000.0)

            arr = np.array(lat_ms, dtype=np.float64)
            p50 = float(np.percentile(arr, 50))
            p99 = float(np.percentile(arr, 99))
            mean_ms = float(np.mean(arr))
            throughput = (bs * 1000.0) / mean_ms
            rows.append(
                {
                    "batch_size": bs,
                    "seq_len": sl,
                    "p50_ms": round(p50, 3),
                    "p99_ms": round(p99, 3),
                    "mean_ms": round(mean_ms, 3),
                    "throughput_qps": round(throughput, 2),
                }
            )
    return rows


def bench_reranker(
    settings: dict[str, Any],
    batch_sizes: list[int],
    seq_lens: list[int],
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    m_cfg = settings["models"]
    onnx_dir = Path(m_cfg["onnx_dir"])
    trt_dir = Path(m_cfg["trt_dir"])
    rr_path = m_cfg["reranker_path"]

    results: dict[str, Any] = {}

    # 1. PyTorch FP16
    _free_cuda()
    base_vram = _vram_used_mib()
    pt_rr = BgeReranker(rr_path, device="cuda", use_fp16=True)

    def pt_fn(ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return pt_rr.model(input_ids=ids, attention_mask=mask).logits

    pt_grid = _measure_grid(pt_fn, batch_sizes, seq_lens, warmup=warmup, iters=iters)
    pt_vram = round(max(0.0, _vram_used_mib() - base_vram), 1)
    results["pytorch_fp16"] = {"vram_mib": pt_vram, "grid": pt_grid}
    del pt_rr
    _free_cuda()

    # 2. ONNX Runtime CUDA (FP16 if present else FP32)
    ort_path = onnx_dir / "bge_reranker_fp16.onnx"
    if not ort_path.exists():
        ort_path = onnx_dir / "bge_reranker_fp32.onnx"
    base_vram = _vram_used_mib()
    ort_rr = AcceleratedBgeReranker(rr_path, ort_path, backend="onnx")
    ort_grid = _measure_grid(
        ort_rr.forward_tensors, batch_sizes, seq_lens, warmup=warmup, iters=iters
    )
    ort_vram = round(max(0.0, _vram_used_mib() - base_vram), 1)
    results["onnx_cuda"] = {
        "artifact": ort_path.name,
        "vram_mib": ort_vram,
        "grid": ort_grid,
    }
    del ort_rr
    _free_cuda()

    # 3. TensorRT FP16
    trt_path = trt_dir / "bge_reranker_fp16.engine"
    base_vram = _vram_used_mib()
    trt_rr = AcceleratedBgeReranker(rr_path, trt_path, backend="tensorrt")
    trt_grid = _measure_grid(
        trt_rr.forward_tensors, batch_sizes, seq_lens, warmup=warmup, iters=iters
    )
    trt_vram = round(max(0.0, _vram_used_mib() - base_vram), 1)
    results["tensorrt_fp16"] = {
        "artifact": trt_path.name,
        "vram_mib": trt_vram,
        "grid": trt_grid,
    }
    del trt_rr
    _free_cuda()
    return results


def bench_embedding(
    settings: dict[str, Any],
    batch_sizes: list[int],
    seq_lens: list[int],
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    m_cfg = settings["models"]
    onnx_dir = Path(m_cfg["onnx_dir"])
    trt_dir = Path(m_cfg["trt_dir"])
    emb_path = m_cfg["embedding_path"]

    results: dict[str, Any] = {}

    # 1. PyTorch FP16
    _free_cuda()
    base_vram = _vram_used_mib()
    pt_enc = BgeM3Encoder(emb_path, device="cuda", use_fp16=True)

    def pt_fn(ids: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            hidden = pt_enc.model(input_ids=ids, attention_mask=mask).last_hidden_state
            dense = torch.nn.functional.normalize(hidden[:, 0].float(), p=2, dim=-1)
            sp = torch.relu(pt_enc.sparse_linear(hidden)).squeeze(-1).float() * mask.float()
            return dense, sp

    pt_grid = _measure_grid(pt_fn, batch_sizes, seq_lens, warmup=warmup, iters=iters)
    pt_vram = round(max(0.0, _vram_used_mib() - base_vram), 1)
    results["pytorch_fp16"] = {"vram_mib": pt_vram, "grid": pt_grid}
    del pt_enc
    _free_cuda()

    # 2. ONNX Runtime CUDA
    ort_path = onnx_dir / "bge_m3_fp16.onnx"
    if not ort_path.exists():
        ort_path = onnx_dir / "bge_m3_fp32.onnx"
    base_vram = _vram_used_mib()
    ort_enc = AcceleratedBgeM3Encoder(emb_path, ort_path, backend="onnx")
    ort_grid = _measure_grid(
        ort_enc.forward_tensors, batch_sizes, seq_lens, warmup=warmup, iters=iters
    )
    ort_vram = round(max(0.0, _vram_used_mib() - base_vram), 1)
    results["onnx_cuda"] = {
        "artifact": ort_path.name,
        "vram_mib": ort_vram,
        "grid": ort_grid,
    }
    del ort_enc
    _free_cuda()

    # 3. TensorRT FP16
    trt_path = trt_dir / "bge_m3_fp16.engine"
    base_vram = _vram_used_mib()
    trt_enc = AcceleratedBgeM3Encoder(emb_path, trt_path, backend="tensorrt")
    trt_grid = _measure_grid(
        trt_enc.forward_tensors, batch_sizes, seq_lens, warmup=warmup, iters=iters
    )
    trt_vram = round(max(0.0, _vram_used_mib() - base_vram), 1)
    results["tensorrt_fp16"] = {
        "artifact": trt_path.name,
        "vram_mib": trt_vram,
        "grid": trt_grid,
    }
    del trt_enc
    _free_cuda()
    return results


def eval_mrr_parity(settings: dict[str, Any]) -> dict[str, Any]:
    """Compare Top-5 ranking parity and MRR@5 relative to PyTorch FP16 reference."""
    m_cfg = settings["models"]
    onnx_dir = Path(m_cfg["onnx_dir"])
    trt_dir = Path(m_cfg["trt_dir"])

    # Reference retrieval with PyTorch FP16
    ref_ret = HybridRetriever(settings=settings, load_reranker=True)
    ref_top1: dict[str, str] = {}
    ref_top5: dict[str, set[str]] = {}
    for q in EVAL_QUERIES:
        hits, _ = ref_ret.retrieve(q, top_k=5, mode="hybrid_rerank")
        ref_top1[q] = hits[0].parent_id if hits else ""
        ref_top5[q] = {h.parent_id for h in hits}
    del ref_ret
    _free_cuda()

    ort_emb = onnx_dir / "bge_m3_fp16.onnx"
    if not ort_emb.exists():
        ort_emb = onnx_dir / "bge_m3_fp32.onnx"
    ort_rr = onnx_dir / "bge_reranker_fp16.onnx"
    if not ort_rr.exists():
        ort_rr = onnx_dir / "bge_reranker_fp32.onnx"

    parity: dict[str, Any] = {"queries": len(EVAL_QUERIES)}
    for backend_name, enc_art, rr_art, btype in [
        (
            "onnx_cuda",
            ort_emb,
            ort_rr,
            "onnx",
        ),
        (
            "tensorrt_fp16",
            trt_dir / "bge_m3_fp16.engine",
            trt_dir / "bge_reranker_fp16.engine",
            "tensorrt",
        ),
    ]:
        ret = HybridRetriever(settings=settings, load_reranker=False)
        ret.encoder = AcceleratedBgeM3Encoder(
            m_cfg["embedding_path"], enc_art, backend=btype
        )
        ret.reranker = AcceleratedBgeReranker(
            m_cfg["reranker_path"], rr_art, backend=btype
        )

        mrr_sum = 0.0
        top1_matches = 0
        overlap5_sum = 0.0
        e2e_ms: list[float] = []

        for q in EVAL_QUERIES:
            hits, timings = ret.retrieve(q, top_k=5, mode="hybrid_rerank")
            e2e_ms.append(timings["total_ms"])
            pids = [h.parent_id for h in hits]
            if pids and pids[0] == ref_top1[q]:
                top1_matches += 1
            if ref_top1[q] in pids:
                mrr_sum += 1.0 / (pids.index(ref_top1[q]) + 1)
            overlap5_sum += len(set(pids) & ref_top5[q]) / 5.0

        parity[backend_name] = {
            "mrr_at_5_vs_pt": round(mrr_sum / len(EVAL_QUERIES), 4),
            "top1_agreement": round(top1_matches / len(EVAL_QUERIES), 4),
            "top5_jaccard_overlap": round(overlap5_sum / len(EVAL_QUERIES), 4),
            "e2e_p50_ms": round(float(np.percentile(e2e_ms, 50)), 2),
            "e2e_p99_ms": round(float(np.percentile(e2e_ms, 99)), 2),
        }
        del ret
        _free_cuda()

    return parity


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 2 Acceleration Benchmark (PyTorch FP16 vs ONNX Runtime CUDA vs TensorRT FP16)",
        "",
        f"Hardware: `NVIDIA GeForce RTX 5060 Ti 16GB (sm_120)`",
        "",
    ]
    for model_key, title in [
        ("reranker", "BGE-Reranker-v2-m3"),
        ("embedding", "BGE-M3 (Dense + Sparse)"),
    ]:
        data = report[model_key]
        lines.append(f"## {title}")
        lines.append(
            f"- VRAM Delta (MiB): PyTorch FP16=`{data['pytorch_fp16']['vram_mib']}`, "
            f"ONNX CUDA=`{data['onnx_cuda']['vram_mib']}`, "
            f"TensorRT FP16=`{data['tensorrt_fp16']['vram_mib']}`"
        )
        lines.append("")
        lines.append(
            "| Batch | Seq | PT P50 (ms) | ORT P50 (ms) | TRT P50 (ms) | PT P99 (ms) | TRT P99 (ms) | TRT Speedup (P50) | TRT QPS |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        pt_rows = data["pytorch_fp16"]["grid"]
        ort_rows = data["onnx_cuda"]["grid"]
        trt_rows = data["tensorrt_fp16"]["grid"]
        for p, o, t in zip(pt_rows, ort_rows, trt_rows):
            speedup = p["p50_ms"] / t["p50_ms"] if t["p50_ms"] > 0 else 0.0
            lines.append(
                f"| {p['batch_size']} | {p['seq_len']} | {p['p50_ms']:.2f} | "
                f"{o['p50_ms']:.2f} | {t['p50_ms']:.2f} | {p['p99_ms']:.2f} | "
                f"{t['p99_ms']:.2f} | **{speedup:.2f}x** | {t['throughput_qps']:.1f} |"
            )
        lines.append("")

    if "mrr_parity" in report:
        lines.append("## End-to-End Retrieval Parity vs PyTorch FP16 (20 Queries)")
        lines.append("")
        lines.append("| Backend | MRR@5 vs PT | Top-1 Agreement | Top-5 Overlap | E2E P50 (ms) | E2E P99 (ms) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for bname in ("onnx_cuda", "tensorrt_fp16"):
            m = report["mrr_parity"][bname]
            lines.append(
                f"| {bname} | {m['mrr_at_5_vs_pt']:.4f} | {m['top1_agreement']:.4f} | "
                f"{m['top5_jaccard_overlap']:.4f} | {m['e2e_p50_ms']:.2f} | {m['e2e_p99_ms']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX vs TensorRT.")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--seqs", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()

    settings = load_settings()
    report = {
        "reranker": bench_reranker(settings, args.batches, args.seqs, args.warmup, args.iters),
        "embedding": bench_embedding(settings, args.batches, args.seqs, args.warmup, args.iters),
        "mrr_parity": eval_mrr_parity(settings),
    }

    reports_dir = Path(settings["project"]["root_dir"]) / "eval" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "accel_benchmark.json"
    md_path = reports_dir / "accel_benchmark.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = format_markdown(report)
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"\nSaved benchmark -> {json_path} & {md_path}")


if __name__ == "__main__":
    main()
