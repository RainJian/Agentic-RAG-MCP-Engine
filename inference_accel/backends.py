"""ONNX Runtime CUDA and TensorRT FP16 inference backends for BGE-M3 and BGE-Reranker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import tensorrt as trt
import torch
from transformers import AutoTokenizer


_TRT_TO_TORCH_DTYPE = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.INT64: torch.int64,
    trt.DataType.INT32: torch.int32,
    trt.DataType.BOOL: torch.bool,
}

_TORCH_TO_NP_DTYPE = {
    torch.float32: np.float32,
    torch.float16: np.float16,
    torch.int64: np.int64,
    torch.int32: np.int32,
}


class TensorRTRunner:
    """Zero-copy TensorRT execution context backed by PyTorch CUDA tensors."""

    def __init__(self, engine_path: str | Path) -> None:
        self.engine_path = Path(engine_path)
        if not self.engine_path.exists():
            raise FileNotFoundError(f"Missing TensorRT engine: {self.engine_path}")

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()

        self.input_names: list[str] = []
        self.output_names: list[str] = []
        self.tensor_dtypes: dict[str, torch.dtype] = {}

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            trt_dt = self.engine.get_tensor_dtype(name)
            self.tensor_dtypes[name] = _TRT_TO_TORCH_DTYPE[trt_dt]
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

    def run(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        stream = self.stream
        prepared: dict[str, torch.Tensor] = {}

        with torch.cuda.stream(stream):
            for name in self.input_names:
                t = inputs[name]
                expected_dtype = self.tensor_dtypes[name]
                if t.dtype != expected_dtype:
                    t = t.to(dtype=expected_dtype)
                if not t.is_cuda or not t.is_contiguous():
                    t = t.cuda().contiguous()
                self.context.set_input_shape(name, tuple(t.shape))
                self.context.set_tensor_address(name, int(t.data_ptr()))
                prepared[name] = t

            outputs: dict[str, torch.Tensor] = {}
            for name in self.output_names:
                out_shape = tuple(self.context.get_tensor_shape(name))
                out_t = torch.empty(
                    out_shape, dtype=self.tensor_dtypes[name], device="cuda"
                )
                self.context.set_tensor_address(name, int(out_t.data_ptr()))
                outputs[name] = out_t

            ok = self.context.execute_async_v3(stream.cuda_stream)
            if not ok:
                raise RuntimeError(f"TensorRT execute_async_v3 failed for {self.engine_path.name}")
        stream.synchronize()
        return outputs


class OnnxGPURunner:
    """ONNX Runtime CUDAExecutionProvider runner with IOBinding on GPU tensors."""

    def __init__(self, onnx_path: str | Path) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Missing ONNX model: {self.onnx_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.output_dtypes: dict[str, torch.dtype] = {}
        for o in self.session.get_outputs():
            self.output_dtypes[o.name] = (
                torch.float16 if "float16" in o.type else torch.float32
            )

    def run(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        io_binding = self.session.io_binding()
        kept_refs: list[torch.Tensor] = []

        for name in self.input_names:
            t = inputs[name]
            if not t.is_cuda or not t.is_contiguous():
                t = t.cuda().contiguous()
            kept_refs.append(t)
            io_binding.bind_input(
                name=name,
                device_type="cuda",
                device_id=0,
                element_type=_TORCH_TO_NP_DTYPE[t.dtype],
                shape=tuple(t.shape),
                buffer_ptr=int(t.data_ptr()),
            )

        bs, seq_len = int(inputs["input_ids"].shape[0]), int(inputs["input_ids"].shape[1])
        prebound: dict[str, torch.Tensor] = {}
        for name in self.output_names:
            out_dt = self.output_dtypes[name]
            if name == "dense_vecs":
                out_shape = (bs, 1024)
            elif name == "sparse_weights":
                out_shape = (bs, seq_len)
            elif name == "logits":
                out_shape = (bs, 1)
            else:
                out_shape = ()
            if out_shape:
                out_t = torch.empty(out_shape, dtype=out_dt, device="cuda")
                prebound[name] = out_t
                io_binding.bind_output(
                    name=name,
                    device_type="cuda",
                    device_id=0,
                    element_type=_TORCH_TO_NP_DTYPE[out_dt],
                    shape=out_shape,
                    buffer_ptr=int(out_t.data_ptr()),
                )
            else:
                io_binding.bind_output(name, device_type="cuda", device_id=0)

        self.session.run_with_iobinding(io_binding)
        io_binding.synchronize_outputs()
        if len(prebound) == len(self.output_names):
            return prebound
        ort_values = io_binding.get_outputs()
        results: dict[str, torch.Tensor] = {}
        for name, ort_val in zip(self.output_names, ort_values):
            results[name] = prebound[name] if name in prebound else torch.from_numpy(ort_val.numpy()).cuda()
        return results


def _pad_min_seq(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pad_token_id: int,
    min_seq: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure seq_len >= TensorRT optimization profile minimum (min_seq=8)."""
    cur_len = int(input_ids.shape[1])
    if cur_len >= min_seq:
        return input_ids, attention_mask
    pad_len = min_seq - cur_len
    bs = int(input_ids.shape[0])
    pad_ids = torch.full((bs, pad_len), pad_token_id, dtype=input_ids.dtype, device=input_ids.device)
    pad_mask = torch.zeros((bs, pad_len), dtype=attention_mask.dtype, device=attention_mask.device)
    return torch.cat([input_ids, pad_ids], dim=1), torch.cat([attention_mask, pad_mask], dim=1)


def _postprocess_bge_m3(
    dense_t: torch.Tensor,
    sparse_w_t: torch.Tensor,
    input_ids_t: torch.Tensor,
    unused_token_ids: set[int],
) -> tuple[np.ndarray, list[tuple[list[int], list[float]]]]:
    dense_np = dense_t.float().cpu().numpy()
    ids_cpu = input_ids_t.cpu().tolist()
    wts_cpu = sparse_w_t.float().cpu().tolist()

    sparse_list: list[tuple[list[int], list[float]]] = []
    for ids, wts in zip(ids_cpu, wts_cpu):
        lexical: dict[int, float] = {}
        for tid, w in zip(ids, wts):
            if w <= 0.0 or tid in unused_token_ids:
                continue
            prev = lexical.get(tid)
            if prev is None or w > prev:
                lexical[tid] = float(w)
        if not lexical:
            sparse_list.append(([], []))
        else:
            items = sorted(lexical.items())
            sparse_list.append(([k for k, _ in items], [v for _, v in items]))
    return dense_np, sparse_list


class AcceleratedBgeM3Encoder:
    """Drop-in replacement for BgeM3Encoder backed by ONNX Runtime or TensorRT."""

    def __init__(
        self,
        tokenizer_path: str,
        artifact_path: str | Path,
        backend: str = "tensorrt",
        max_length: int = 512,
    ) -> None:
        self.backend = backend
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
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
        if backend == "tensorrt":
            self.runner: Any = TensorRTRunner(artifact_path)
        elif backend == "onnx":
            self.runner = OnnxGPURunner(artifact_path)
        else:
            raise ValueError(f"Unsupported accelerated backend: {backend}")

    def forward_tensors(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outs = self.runner.run(
            {"input_ids": input_ids, "attention_mask": attention_mask}
        )
        return outs["dense_vecs"], outs["sparse_weights"]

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
            ).to("cuda")
            pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 1
            inp_ids, att_mask = _pad_min_seq(
                inputs["input_ids"], inputs["attention_mask"], pad_token_id=pad_id, min_seq=8
            )
            dense_t, sparse_w_t = self.forward_tensors(inp_ids, att_mask)
            d_np, sp_list = _postprocess_bge_m3(
                dense_t, sparse_w_t, inp_ids, self.unused_token_ids
            )
            all_dense.append(d_np)
            all_sparse.extend(sp_list)

        dense_mat = np.concatenate(all_dense, axis=0) if all_dense else np.empty((0, 1024))
        return dense_mat, all_sparse


class AcceleratedBgeReranker:
    """Drop-in replacement for BgeReranker backed by ONNX Runtime or TensorRT."""

    def __init__(
        self,
        tokenizer_path: str,
        artifact_path: str | Path,
        backend: str = "tensorrt",
        max_length: int = 512,
    ) -> None:
        self.backend = backend
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        if backend == "tensorrt":
            self.runner: Any = TensorRTRunner(artifact_path)
        elif backend == "onnx":
            self.runner = OnnxGPURunner(artifact_path)
        else:
            raise ValueError(f"Unsupported accelerated backend: {backend}")

    def forward_tensors(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        outs = self.runner.run(
            {"input_ids": input_ids, "attention_mask": attention_mask}
        )
        return outs["logits"]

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
            ).to("cuda")
            pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 1
            inp_ids, att_mask = _pad_min_seq(
                inputs["input_ids"], inputs["attention_mask"], pad_token_id=pad_id, min_seq=8
            )
            logits = self.forward_tensors(inp_ids, att_mask).view(-1).float()
            probs = torch.sigmoid(logits)
            scores.extend(probs.cpu().tolist())
        return scores
