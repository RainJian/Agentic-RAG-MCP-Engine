"""Export BGE-M3 (Dense+Sparse) and BGE-Reranker-v2-m3 to dynamic-axis ONNX models."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings


class BgeM3OnnxWrapper(torch.nn.Module):
    """Unified BGE-M3 module outputting normalized dense vectors and token sparse weights."""

    def __init__(self, model_path: str, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_path, dtype=dtype)
        self.sparse_linear = torch.nn.Linear(
            self.backbone.config.hidden_size, 1, dtype=dtype
        )
        sparse_pt = Path(model_path) / "sparse_linear.pt"
        state = torch.load(sparse_pt, map_location="cpu", weights_only=True)
        self.sparse_linear.load_state_dict(state)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = out.last_hidden_state
        dense = F.normalize(last_hidden[:, 0].float(), p=2, dim=-1)
        sparse_weights = torch.relu(self.sparse_linear(last_hidden)).squeeze(-1).float()
        sparse_weights = sparse_weights * attention_mask.float()
        return dense, sparse_weights


class BgeRerankerOnnxWrapper(torch.nn.Module):
    """BGE-Reranker-v2-m3 wrapper outputting raw logits."""

    def __init__(self, model_path: str, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path, dtype=dtype
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits.float()


def _finalize_onnx(tmp_onnx: Path, dest_onnx: Path, use_external_data: bool) -> None:
    """Optionally simplify via onnxslim and pack cleanly to dest_onnx (+ single .onnx.data if >2GB)."""
    model = None
    try:
        import onnxslim  # type: ignore

        print(f"Simplifying {dest_onnx.name} with onnxslim...", flush=True)
        model = onnxslim.slim(str(tmp_onnx))
    except Exception as exc:
        print(f"[info] onnxslim skipped ({exc}), loading raw ONNX...", flush=True)
        model = onnx.load(str(tmp_onnx), load_external_data=True)

    for stale in dest_onnx.parent.glob(f"{dest_onnx.stem}.onnx*"):
        stale.unlink()

    if use_external_data:
        data_name = f"{dest_onnx.stem}.onnx.data"
        onnx.save_model(
            model,
            str(dest_onnx),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=data_name,
        )
    else:
        onnx.save(model, str(dest_onnx))
    print(f"Saved clean ONNX -> {dest_onnx}", flush=True)


def _verify_ort_parity(
    pt_outputs: list[np.ndarray],
    onnx_path: Path,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    label: str,
) -> None:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    ort_outs = sess.run(
        None,
        {"input_ids": input_ids, "attention_mask": attention_mask},
    )
    print(f"[Parity Check - {label}] ORT providers={sess.get_providers()}", flush=True)
    for idx, (pt_arr, ort_arr) in enumerate(zip(pt_outputs, ort_outs)):
        max_diff = float(np.max(np.abs(pt_arr - ort_arr)))
        mean_diff = float(np.mean(np.abs(pt_arr - ort_arr)))
        print(
            f"  output[{idx}] shape={ort_arr.shape} max_abs_diff={max_diff:.6f} "
            f"mean_abs_diff={mean_diff:.6f}",
            flush=True,
        )


def export_bge_m3(model_path: str, out_dir: Path, precision: str = "fp32") -> Path:
    dtype = torch.float16 if precision == "fp16" else torch.float32
    device = "cuda" if (precision == "fp16" and torch.cuda.is_available()) else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    wrapper = BgeM3OnnxWrapper(model_path, dtype=dtype).to(device).eval()

    sample = tokenizer(
        [
            "PagedAttention reduces KV cache memory waste in LLM serving.",
            "Corrective RAG evaluates retrieved passage relevance before generation.",
        ],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():
        pt_dense, pt_sparse = wrapper(sample["input_ids"], sample["attention_mask"])

    stem = f"bge_m3_{precision}"
    dest_onnx = out_dir / f"{stem}.onnx"

    with tempfile.TemporaryDirectory(prefix=f"{stem}_") as tmp_dir:
        tmp_onnx = Path(tmp_dir) / f"{stem}.onnx"
        print(f"Exporting BGE-M3 ({precision}) -> {tmp_onnx}", flush=True)
        torch.onnx.export(
            wrapper,
            (sample["input_ids"], sample["attention_mask"]),
            str(tmp_onnx),
            input_names=["input_ids", "attention_mask"],
            output_names=["dense_vecs", "sparse_weights"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "dense_vecs": {0: "batch_size"},
                "sparse_weights": {0: "batch_size", 1: "seq_len"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        _finalize_onnx(tmp_onnx, dest_onnx, use_external_data=(precision == "fp32"))

    _verify_ort_parity(
        [pt_dense.cpu().numpy(), pt_sparse.cpu().numpy()],
        dest_onnx,
        sample["input_ids"].cpu().numpy().astype(np.int64),
        sample["attention_mask"].cpu().numpy().astype(np.int64),
        label=stem,
    )
    del wrapper
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dest_onnx


def export_reranker(model_path: str, out_dir: Path, precision: str = "fp32") -> Path:
    dtype = torch.float16 if precision == "fp16" else torch.float32
    device = "cuda" if (precision == "fp16" and torch.cuda.is_available()) else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    wrapper = BgeRerankerOnnxWrapper(model_path, dtype=dtype).to(device).eval()

    sample = tokenizer(
        [
            ["What is PagedAttention?", "PagedAttention manages KV cache blocks like virtual memory."],
            ["What is CRAG?", "DPO aligns language models using pairwise human preferences."],
        ],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():
        pt_logits = wrapper(sample["input_ids"], sample["attention_mask"])

    stem = f"bge_reranker_{precision}"
    dest_onnx = out_dir / f"{stem}.onnx"

    with tempfile.TemporaryDirectory(prefix=f"{stem}_") as tmp_dir:
        tmp_onnx = Path(tmp_dir) / f"{stem}.onnx"
        print(f"Exporting BGE-Reranker ({precision}) -> {tmp_onnx}", flush=True)
        torch.onnx.export(
            wrapper,
            (sample["input_ids"], sample["attention_mask"]),
            str(tmp_onnx),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "logits": {0: "batch_size"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        _finalize_onnx(tmp_onnx, dest_onnx, use_external_data=(precision == "fp32"))

    _verify_ort_parity(
        [pt_logits.cpu().numpy()],
        dest_onnx,
        sample["input_ids"].cpu().numpy().astype(np.int64),
        sample["attention_mask"].cpu().numpy().astype(np.int64),
        label=stem,
    )
    del wrapper
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dest_onnx


def convert_fp32_to_fp16(fp32_onnx: Path, fp16_onnx: Path) -> Path:
    """Convert a verified FP32 ONNX model to FP16 safely via onnxconverter-common."""
    from onnxconverter_common import float16

    print(f"Converting {fp32_onnx.name} -> {fp16_onnx.name} (FP16)...", flush=True)
    model_fp32 = onnx.load(str(fp32_onnx), load_external_data=True)
    model_fp16 = float16.convert_float_to_float16(
        model_fp32,
        keep_io_types=False,
        disable_shape_infer=True,
    )
    for node in model_fp16.graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == onnx.TensorProto.FLOAT:
                    attr.i = onnx.TensorProto.FLOAT16
    for out in model_fp16.graph.output:
        if out.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
            out.type.tensor_type.elem_type = onnx.TensorProto.FLOAT16
    del model_fp16.graph.value_info[:]
    model_fp16 = onnx.shape_inference.infer_shapes(model_fp16)
    for stale in fp16_onnx.parent.glob(f"{fp16_onnx.stem}.onnx*"):
        stale.unlink()
    onnx.save(model_fp16, str(fp16_onnx))
    # Verify ORT CUDA can load the FP16 ONNX graph
    sess = ort.InferenceSession(
        str(fp16_onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    size_mb = fp16_onnx.stat().st_size / (1024 * 1024)
    print(
        f"Saved & verified FP16 ONNX -> {fp16_onnx} ({size_mb:.1f} MB, providers={sess.get_providers()})",
        flush=True,
    )
    return fp16_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BGE-M3 and BGE-Reranker to dynamic ONNX.")
    parser.add_argument(
        "--precisions",
        nargs="+",
        default=["fp32", "fp16"],
        choices=["fp32", "fp16"],
        help="Export precision variants (fp32 base, fp16 converted from fp32 for ORT/TRT11).",
    )
    parser.add_argument(
        "--convert-fp16-only",
        action="store_true",
        help="Skip FP32 export and convert existing *_fp32.onnx files to *_fp16.onnx.",
    )
    args = parser.parse_args()

    settings = load_settings()
    m_cfg = settings["models"]
    out_dir = Path(m_cfg["onnx_dir"])
    if out_dir.exists():
        # Remove loose tensor fragments from earlier interrupted export if any
        for p in out_dir.iterdir():
            if p.is_file() and not p.name.endswith((".onnx", ".onnx.data")):
                p.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.convert_fp16_only:
        for stem in ("bge_m3", "bge_reranker"):
            src = out_dir / f"{stem}_fp32.onnx"
            dst = out_dir / f"{stem}_fp16.onnx"
            if src.exists():
                convert_fp32_to_fp16(src, dst)
        return

    if "fp32" in args.precisions:
        export_bge_m3(m_cfg["embedding_path"], out_dir, precision="fp32")
        export_reranker(m_cfg["reranker_path"], out_dir, precision="fp32")
    if "fp16" in args.precisions:
        for stem in ("bge_m3", "bge_reranker"):
            src = out_dir / f"{stem}_fp32.onnx"
            dst = out_dir / f"{stem}_fp16.onnx"
            if src.exists():
                convert_fp32_to_fp16(src, dst)


if __name__ == "__main__":
    main()
