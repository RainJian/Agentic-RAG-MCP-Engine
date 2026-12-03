"""Hybrid Dense + Sparse (BGE-M3) + RRF (Qdrant) + Cross-Encoder Reranker (BGE-Reranker-v2-m3)."""

from __future__ import annotations

import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from qdrant_client import QdrantClient, models
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings


@dataclass
class RetrievalHit:
    parent_id: str
    child_id: str
    doc_name: str
    page_num: int
    page_start: int
    page_end: int
    section: str
    text: str
    child_text: str
    rrf_score: float
    rerank_score: float | None
    has_table: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BgeM3Encoder:
    """PyTorch FP16 BGE-M3 encoder producing both dense (1024d) and learned sparse vectors."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        use_fp16: bool = True,
        max_length: int = 512,
    ) -> None:
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.dtype = torch.float16 if (use_fp16 and self.device == "cuda") else torch.float32
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path, dtype=self.dtype).to(self.device)
        self.model.eval()

        self.sparse_linear = torch.nn.Linear(self.model.config.hidden_size, 1, dtype=self.dtype)
        sparse_weights_path = Path(model_path) / "sparse_linear.pt"
        if sparse_weights_path.exists():
            state = torch.load(sparse_weights_path, map_location="cpu", weights_only=True)
            self.sparse_linear.load_state_dict(state)
        else:
            raise FileNotFoundError(
                f"Expected sparse_linear.pt in {model_path} for BGE-M3 sparse encoding."
            )
        self.sparse_linear = self.sparse_linear.to(self.device)
        self.sparse_linear.eval()

        self.unused_token_ids = {
            tid
            for tid in (
                self.tokenizer.cls_token_id,
                self.tokenizer.eos_token_id,
                self.tokenizer.pad_token_id,
                self.tokenizer.unk_token_id,
            )
            if tid is not None
        }

    @torch.inference_mode()
    def encode(
        self, texts: list[str], batch_size: int = 16
    ) -> tuple[np.ndarray, list[tuple[list[int], list[float]]]]:
        all_dense: list[np.ndarray] = []
        all_sparse: list[tuple[list[int], list[float]]] = []

        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            outputs = self.model(**inputs)
            last_hidden = outputs.last_hidden_state

            # Dense: CLS pooling + L2 normalize
            dense = F.normalize(last_hidden[:, 0].float(), p=2, dim=-1)
            all_dense.append(dense.cpu().numpy())

            # Sparse: ReLU(sparse_linear(last_hidden)) aggregated by max weight per token_id
            token_weights = torch.relu(self.sparse_linear(last_hidden)).squeeze(-1).float()
            token_weights = token_weights * inputs["attention_mask"].float()

            input_ids_cpu = inputs["input_ids"].cpu().tolist()
            weights_cpu = token_weights.cpu().tolist()

            for ids, wts in zip(input_ids_cpu, weights_cpu):
                lexical: dict[int, float] = {}
                for tid, w in zip(ids, wts):
                    if w <= 0.0 or tid in self.unused_token_ids:
                        continue
                    prev = lexical.get(tid)
                    if prev is None or w > prev:
                        lexical[tid] = float(w)
                if not lexical:
                    all_sparse.append(([], []))
                else:
                    sorted_items = sorted(lexical.items())
                    all_sparse.append(
                        ([k for k, _ in sorted_items], [v for _, v in sorted_items])
                    )

        dense_mat = np.concatenate(all_dense, axis=0) if all_dense else np.empty((0, 1024))
        return dense_mat, all_sparse


class BgeReranker:
    """PyTorch FP16 Cross-Encoder reranker (BAAI/bge-reranker-v2-m3)."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        use_fp16: bool = True,
        max_length: int = 512,
    ) -> None:
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.dtype = torch.float16 if (use_fp16 and self.device == "cuda") else torch.float32
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path, dtype=self.dtype
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def score(self, query: str, passages: list[str], batch_size: int = 16) -> list[float]:
        if not passages:
            return []
        scores: list[float] = []
        for start in range(0, len(passages), batch_size):
            batch_passages = passages[start : start + batch_size]
            pairs = [[query, p] for p in batch_passages]
            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**inputs).logits.view(-1).float()
            probs = torch.sigmoid(logits)
            scores.extend(probs.cpu().tolist())
        return scores


class HybridRetriever:
    """Qdrant Dense + Sparse RRF retriever with Parent-Child deduplication and BGE-Reranker."""

    def __init__(
        self,
        settings: dict[str, Any] | None = None,
        load_reranker: bool = True,
    ) -> None:
        self.settings = settings or load_settings()
        q_cfg = self.settings["qdrant"]
        m_cfg = self.settings["models"]
        r_cfg = self.settings["retrieval"]

        self.collection_name = q_cfg["collection_name"]
        self.client = QdrantClient(
            host=q_cfg["host"],
            port=int(q_cfg["port"]),
            timeout=30.0,
            check_compatibility=False,
        )

        emb_source = (
            m_cfg["embedding_path"]
            if Path(m_cfg["embedding_path"]).exists()
            else m_cfg["embedding_repo"]
        )
        backend = str(m_cfg.get("accel_backend", "pytorch")).lower()
        self.encoder: Any = self._init_encoder(backend, emb_source, m_cfg)

        self.reranker: Any = None
        if load_reranker:
            rr_source = (
                m_cfg["reranker_path"]
                if Path(m_cfg["reranker_path"]).exists()
                else m_cfg["reranker_repo"]
            )
            self.reranker = self._init_reranker(backend, rr_source, m_cfg)

        self.default_dense_k = int(r_cfg["dense_top_k"])
        self.default_sparse_k = int(r_cfg["sparse_top_k"])
        self.default_top_k = int(r_cfg["rerank_top_k"])

    @staticmethod
    def _init_encoder(backend: str, emb_source: str, m_cfg: dict[str, Any]) -> Any:
        if backend == "tensorrt":
            trt_path = Path(m_cfg["trt_dir"]) / "bge_m3_fp16.engine"
            if trt_path.exists():
                from inference_accel.backends import AcceleratedBgeM3Encoder

                return AcceleratedBgeM3Encoder(emb_source, trt_path, backend="tensorrt")
        elif backend == "onnx":
            onnx_dir = Path(m_cfg["onnx_dir"])
            onnx_path = onnx_dir / "bge_m3_fp16.onnx"
            if not onnx_path.exists():
                onnx_path = onnx_dir / "bge_m3_fp32.onnx"
            if onnx_path.exists():
                from inference_accel.backends import AcceleratedBgeM3Encoder

                return AcceleratedBgeM3Encoder(emb_source, onnx_path, backend="onnx")
        return BgeM3Encoder(
            emb_source,
            device=m_cfg["device"],
            use_fp16=bool(m_cfg["use_fp16"]),
        )

    @staticmethod
    def _init_reranker(backend: str, rr_source: str, m_cfg: dict[str, Any]) -> Any:
        if backend == "tensorrt":
            trt_path = Path(m_cfg["trt_dir"]) / "bge_reranker_fp16.engine"
            if trt_path.exists():
                from inference_accel.backends import AcceleratedBgeReranker

                return AcceleratedBgeReranker(rr_source, trt_path, backend="tensorrt")
        elif backend == "onnx":
            onnx_dir = Path(m_cfg["onnx_dir"])
            onnx_path = onnx_dir / "bge_reranker_fp16.onnx"
            if not onnx_path.exists():
                onnx_path = onnx_dir / "bge_reranker_fp32.onnx"
            if onnx_path.exists():
                from inference_accel.backends import AcceleratedBgeReranker

                return AcceleratedBgeReranker(rr_source, onnx_path, backend="onnx")
        return BgeReranker(
            rr_source,
            device=m_cfg["device"],
            use_fp16=bool(m_cfg["use_fp16"]),
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
        filter_doc: str | None = None,
        mode: str = "hybrid_rerank",
    ) -> tuple[list[RetrievalHit], dict[str, float]]:
        """Execute retrieval in 'dense', 'hybrid', or 'hybrid_rerank' mode."""
        t0 = time.perf_counter()
        top_k = top_k or self.default_top_k
        dense_top_k = dense_top_k or self.default_dense_k
        sparse_top_k = sparse_top_k or self.default_sparse_k

        q_filter = None
        if filter_doc:
            q_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_name",
                        match=models.MatchText(text=filter_doc),
                    )
                ]
            )

        t_enc0 = time.perf_counter()
        dense_vecs, sparse_vecs = self.encoder.encode([query], batch_size=1)
        dense_vec = dense_vecs[0].tolist()
        sp_indices, sp_values = sparse_vecs[0]
        t_enc = (time.perf_counter() - t_enc0) * 1000.0

        t_q0 = time.perf_counter()
        candidate_limit = max(top_k * 4, dense_top_k)
        if mode == "dense":
            resp = self.client.query_points(
                collection_name=self.collection_name,
                query=dense_vec,
                using="dense",
                query_filter=q_filter,
                limit=candidate_limit,
                with_payload=True,
            )
        else:
            prefetch = [
                models.Prefetch(
                    query=dense_vec,
                    using="dense",
                    filter=q_filter,
                    limit=dense_top_k,
                )
            ]
            if sp_indices:
                prefetch.append(
                    models.Prefetch(
                        query=models.SparseVector(indices=sp_indices, values=sp_values),
                        using="sparse",
                        filter=q_filter,
                        limit=sparse_top_k,
                    )
                )
            resp = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=candidate_limit,
                with_payload=True,
            )
        t_qdrant = (time.perf_counter() - t_q0) * 1000.0

        # Parent-Child deduplication (keep highest RRF/dense rank per parent_id)
        dedup_hits: list[RetrievalHit] = []
        seen_parents: set[str] = set()
        for pt in resp.points:
            p = pt.payload or {}
            pid = str(p.get("parent_id", pt.id))
            if pid in seen_parents:
                continue
            seen_parents.add(pid)
            dedup_hits.append(
                RetrievalHit(
                    parent_id=pid,
                    child_id=str(p.get("child_id", "")),
                    doc_name=str(p.get("doc_name", "")),
                    page_num=int(p.get("page_num", 0)),
                    page_start=int(p.get("page_start", 0)),
                    page_end=int(p.get("page_end", 0)),
                    section=str(p.get("section", "")),
                    text=str(p.get("parent_text", p.get("text", ""))),
                    child_text=str(p.get("text", "")),
                    rrf_score=float(pt.score),
                    rerank_score=None,
                    has_table=bool(p.get("has_table", False)),
                )
            )

        t_rerank = 0.0
        if mode == "hybrid_rerank" and self.reranker is not None and dedup_hits:
            t_rr0 = time.perf_counter()
            passages = [f"[{h.doc_name} | {h.section}]\n{h.text}" for h in dedup_hits]
            rr_scores = self.reranker.score(query, passages)
            for h, s in zip(dedup_hits, rr_scores):
                h.rerank_score = float(s)
            dedup_hits.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
            t_rerank = (time.perf_counter() - t_rr0) * 1000.0

        final_hits = dedup_hits[:top_k]
        timings = {
            "encode_ms": round(t_enc, 2),
            "qdrant_ms": round(t_qdrant, 2),
            "rerank_ms": round(t_rerank, 2),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return final_hits, timings
