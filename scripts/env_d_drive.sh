#!/usr/bin/env bash
# 强制所有缓存、模型下载、虚拟环境与 Python 安装路径指向 D 盘（WSL2 ext4 位于 D:\WSL\Ubuntu-22.04）
export HF_HOME="/mnt/d/AI_Cache/huggingface"
export HUGGINGFACE_HUB_CACHE="/mnt/d/AI_Cache/huggingface/hub"
export TRANSFORMERS_CACHE="/mnt/d/AI_Cache/huggingface/hub"
export TORCH_HOME="/mnt/d/AI_Cache/torch"
export PIP_CACHE_DIR="/mnt/d/AI_Cache/pip"
export UV_CACHE_DIR="/mnt/d/AI_Cache/uv"
export UV_LINK_MODE="copy"
export UV_PYTHON_INSTALL_DIR="/mnt/d/AI_Cache/uv_python"
export UV_PROJECT_ENVIRONMENT="/home/j7805/agentic_rag_venv"
export XDG_CACHE_HOME="/mnt/d/AI_Cache/xdg"
export HF_ENDPOINT="https://hf-mirror.com"
export PATH="/mnt/d/AI_Cache/uv_bin:$PATH"

mkdir -p \
  "$HF_HOME" \
  "$HUGGINGFACE_HUB_CACHE" \
  "$TORCH_HOME" \
  "$PIP_CACHE_DIR" \
  "$UV_CACHE_DIR" \
  "$UV_PYTHON_INSTALL_DIR" \
  "$XDG_CACHE_HOME" \
  "/mnt/d/AI_Models" \
  "/mnt/d/Agentic-RAG-MCP-Engine/data/qdrant_storage" \
  "/mnt/d/Agentic-RAG-MCP-Engine/data/processed"
