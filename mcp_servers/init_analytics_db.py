"""Seed DuckDB analytics database on D-drive with real corpus & Phase 2 benchmark data."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings


def _infer_category(slug: str) -> str:
    s = slug.lower()
    if any(k in s for k in ("rag", "crag", "hyde", "bge", "raptor", "colbert", "flare", "bm25")):
        return "RAG & Retrieval"
    if any(k in s for k in ("react", "tool", "reflexion", "tot", "autogen", "metagpt", "gorilla", "memgpt", "swe", "osworld", "critic", "compiler", "agent")):
        return "Agents & Tool Use"
    if any(k in s for k in ("vllm", "awq", "speculative", "flashattention", "gptq", "smoothquant", "mamba", "medusa", "sarathi", "eagle", "gqa", "streamingllm")):
        return "Inference & Quantization"
    return "Alignment & Foundation Models"


def build_analytics_db(db_path: Path | None = None) -> Path:
    settings = load_settings()
    root = Path(settings["project"]["root_dir"])
    db_path = db_path or (root / "data" / "analytics.duckdb")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    manifest_path = Path(settings["ingestion"]["raw_docs_dir"]) / "corpus_manifest.json"
    parents_path = Path(settings["ingestion"]["processed_dir"]) / "parents.jsonl"
    children_path = Path(settings["ingestion"]["processed_dir"]) / "children.jsonl"
    bench_path = root / "eval" / "reports" / "accel_benchmark.json"

    parent_counts: dict[str, int] = defaultdict(int)
    if parents_path.exists():
        with parents_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    parent_counts[row["doc_name"]] += 1

    child_counts: dict[str, int] = defaultdict(int)
    table_counts: dict[str, int] = defaultdict(int)
    if children_path.exists():
        with children_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    child_counts[row["doc_name"]] += 1
                    if row.get("has_table"):
                        table_counts[row["doc_name"]] += 1

    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE corpus_papers (
                doc_name VARCHAR PRIMARY KEY,
                arxiv_id VARCHAR,
                slug VARCHAR,
                title VARCHAR,
                category VARCHAR,
                file_mb DOUBLE,
                parent_chunks INTEGER,
                child_chunks INTEGER,
                table_chunks INTEGER
            )
            """
        )
        if manifest_path.exists():
            manifest: list[dict[str, Any]] = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
            for item in manifest:
                fname = item["file"]
                con.execute(
                    "INSERT INTO corpus_papers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        fname,
                        item.get("arxiv_id", ""),
                        item.get("slug", ""),
                        item.get("title", ""),
                        _infer_category(item.get("slug", "")),
                        round(item.get("bytes", 0) / (1024 * 1024), 3),
                        parent_counts.get(fname, 0),
                        child_counts.get(fname, 0),
                        table_counts.get(fname, 0),
                    ],
                )

        con.execute(
            """
            CREATE TABLE accel_benchmarks (
                model_name VARCHAR,
                backend VARCHAR,
                vram_mib DOUBLE,
                batch_size INTEGER,
                seq_len INTEGER,
                p50_ms DOUBLE,
                p99_ms DOUBLE,
                mean_ms DOUBLE,
                throughput_qps DOUBLE
            )
            """
        )
        con.execute(
            """
            CREATE TABLE retrieval_parity (
                backend VARCHAR PRIMARY KEY,
                queries INTEGER,
                mrr_at_5_vs_pt DOUBLE,
                top1_agreement DOUBLE,
                top5_jaccard_overlap DOUBLE,
                e2e_p50_ms DOUBLE,
                e2e_p99_ms DOUBLE
            )
            """
        )

        if bench_path.exists():
            bench = json.loads(bench_path.read_text(encoding="utf-8"))
            for model_key in ("reranker", "embedding"):
                m_data = bench.get(model_key, {})
                for backend, b_info in m_data.items():
                    vram = float(b_info.get("vram_mib", 0.0))
                    for row in b_info.get("grid", []):
                        con.execute(
                            "INSERT INTO accel_benchmarks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            [
                                model_key,
                                backend,
                                vram,
                                int(row["batch_size"]),
                                int(row["seq_len"]),
                                float(row["p50_ms"]),
                                float(row["p99_ms"]),
                                float(row["mean_ms"]),
                                float(row["throughput_qps"]),
                            ],
                        )
            parity = bench.get("mrr_parity", {})
            q_cnt = int(parity.get("queries", 0))
            for bname in ("onnx_cuda", "tensorrt_fp16"):
                if bname in parity:
                    p = parity[bname]
                    con.execute(
                        "INSERT INTO retrieval_parity VALUES (?, ?, ?, ?, ?, ?, ?)",
                        [
                            bname,
                            q_cnt,
                            float(p["mrr_at_5_vs_pt"]),
                            float(p["top1_agreement"]),
                            float(p["top5_jaccard_overlap"]),
                            float(p["e2e_p50_ms"]),
                            float(p["e2e_p99_ms"]),
                        ],
                    )
    finally:
        con.close()

    print(f"Initialized DuckDB analytics database -> {db_path}")
    return db_path


if __name__ == "__main__":
    build_analytics_db()
