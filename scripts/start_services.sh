#!/usr/bin/env bash
set -euo pipefail

source /mnt/d/Agentic-RAG-MCP-Engine/scripts/env_d_drive.sh

export CUDA_HOME="/home/j7805/cuda_toolkit"
export PATH="/home/j7805/cuda_toolkit/bin:/home/j7805/llm_plan/venvs/task_a/bin:/home/j7805/llm_plan/venvs/task_b/bin:$PATH"

MODEL_PATH="/home/j7805/llm_plan/models/qwen2.5-7b-instruct-awq"
SFT_LORA_PATH="/mnt/d/Agentic-RAG-MCP-Engine/alignment/checkpoints/sft_lora"
LORA_PATH="/mnt/d/Agentic-RAG-MCP-Engine/alignment/checkpoints/dpo_lora"
LOG_DIR="/mnt/d/Agentic-RAG-MCP-Engine/logs"
mkdir -p "$LOG_DIR"

echo "Ensuring Qdrant container is running..."
cd /mnt/d/Agentic-RAG-MCP-Engine
docker compose up -d qdrant

if curl -s http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
  echo "vLLM is already running on 127.0.0.1:8000."
else
  echo "Starting vLLM AWQ server on 127.0.0.1:8000 (gpu-memory-utilization=0.62)..."
  LORA_MODULES=""
  if [ -d "$SFT_LORA_PATH" ] && [ -f "$SFT_LORA_PATH/adapter_config.json" ]; then
    echo "Detected SFT LoRA adapter at $SFT_LORA_PATH ('sft_agent')..."
    LORA_MODULES="$LORA_MODULES sft_agent=$SFT_LORA_PATH"
  fi
  if [ -d "$LORA_PATH" ] && [ -f "$LORA_PATH/adapter_config.json" ]; then
    echo "Detected DPO LoRA adapter at $LORA_PATH ('dpo_agent')..."
    LORA_MODULES="$LORA_MODULES dpo_agent=$LORA_PATH"
  fi
  LORA_ARGS=""
  if [ -n "$LORA_MODULES" ]; then
    LORA_ARGS="--enable-lora --lora-modules $LORA_MODULES --max-lora-rank 16 --max-loras 2"
  fi

  nohup /home/j7805/llm_plan/venvs/task_b/bin/vllm serve "$MODEL_PATH" \
    --served-model-name qwen2.5-7b-instruct-awq \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.62 \
    $LORA_ARGS \
    > "$LOG_DIR/vllm.log" 2>&1 &

  echo "Waiting for vLLM /v1/models..."
  READY=0
  for i in $(seq 1 180); do
    if curl -s http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
      echo "vLLM is ready!"
      READY=1
      break
    fi
    sleep 2
  done
  if [ "$READY" -ne 1 ]; then
    echo "ERROR: vLLM failed to become ready within 360s. Check $LOG_DIR/vllm.log"
    exit 1
  fi
fi
