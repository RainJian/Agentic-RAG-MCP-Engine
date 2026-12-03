"""Download BAAI/bge-m3 and BAAI/bge-reranker-v2-m3 to D:\\AI_Models via hf-mirror."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/mnt/d/AI_Cache/huggingface")

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings


def download_model(repo_id: str, local_dir: str) -> Path:
    dest = Path(local_dir)
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id} -> {dest} (HF_ENDPOINT={os.environ.get('HF_ENDPOINT')})")
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        ignore_patterns=["*.onnx", "*.onnx_data", "flax_model*", "tf_model*", "rust_model*"],
        max_workers=4,
    )
    print(f"Ready: {path}")
    return Path(path)


def main() -> None:
    settings = load_settings()
    models = settings["models"]
    download_model(models["embedding_repo"], models["embedding_path"])
    download_model(models["reranker_repo"], models["reranker_path"])


if __name__ == "__main__":
    main()
