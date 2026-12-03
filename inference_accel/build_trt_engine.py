"""Compile TensorRT FP16 engines with dynamic shape profiles for BGE-M3 and BGE-Reranker."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import tensorrt as trt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    min_shape: tuple[int, int] = (1, 8),
    opt_shape: tuple[int, int] = (8, 256),
    max_shape: tuple[int, int] = (32, 512),
    fp16: bool = True,
    workspace_gb: float = 4.0,
) -> Path:
    if not onnx_path.exists():
        raise FileNotFoundError(f"Missing ONNX file: {onnx_path}")

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network_flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED") and "fp16" in onnx_path.stem:
        network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        print("Using TensorRT STRONGLY_TYPED network mode for FP16 ONNX.")
    elif hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    print(f"Parsing ONNX model: {onnx_path}")
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT ONNX parse failed:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1024**3))
    )
    if fp16 and hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)
        print("Enabled BuilderFlag.FP16")

    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        profile.set_shape(inp.name, min_shape, opt_shape, max_shape)
        print(
            f"  Dynamic profile for '{inp.name}': "
            f"min={min_shape}, opt={opt_shape}, max={max_shape}"
        )
    config.add_optimization_profile(profile)

    t0 = time.perf_counter()
    print(f"Building TensorRT engine -> {engine_path} (this may take 1-3 min)...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"Failed to build serialized TensorRT engine for {onnx_path}")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    elapsed = time.perf_counter() - t0
    size_mb = engine_path.stat().st_size / (1024 * 1024)
    print(f"Built {engine_path.name} ({size_mb:.1f} MB) in {elapsed:.1f}s")
    return engine_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TensorRT FP16 engines from ONNX.")
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["bge_m3", "bge_reranker"],
        choices=["bge_m3", "bge_reranker"],
    )
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--max-seq", type=int, default=512)
    args = parser.parse_args()

    settings = load_settings()
    m_cfg = settings["models"]
    onnx_dir = Path(m_cfg["onnx_dir"])
    trt_dir = Path(m_cfg["trt_dir"])
    trt_dir.mkdir(parents=True, exist_ok=True)

    for target in args.targets:
        # In TensorRT 11 (strongly typed), feed FP16 ONNX directly for FP16 engine
        onnx_fp16 = onnx_dir / f"{target}_fp16.onnx"
        onnx_fp32 = onnx_dir / f"{target}_fp32.onnx"
        src_onnx = onnx_fp16 if onnx_fp16.exists() else onnx_fp32
        out_engine = trt_dir / f"{target}_fp16.engine"
        build_engine(
            src_onnx,
            out_engine,
            min_shape=(1, 8),
            opt_shape=(8, 256),
            max_shape=(args.max_batch, args.max_seq),
            fp16=True,
        )


if __name__ == "__main__":
    main()
