#!/usr/bin/env bash
set -euo pipefail

source /mnt/d/Agentic-RAG-MCP-Engine/scripts/env_d_drive.sh
cd /mnt/d/Agentic-RAG-MCP-Engine

bash /mnt/d/Agentic-RAG-MCP-Engine/scripts/start_services.sh

LOG_DIR="/mnt/d/Agentic-RAG-MCP-Engine/logs"
mkdir -p "$LOG_DIR"

pkill -f "uvicorn api.server:app" || true
pkill -f "streamlit run" || true
sleep 1

echo "Starting FastAPI Gateway on 0.0.0.0:8080..."
/home/j7805/agentic_rag_venv/bin/uvicorn api.server:app \
  --host 0.0.0.0 --port 8080 \
  > "$LOG_DIR/fastapi.log" 2>&1 &
FASTAPI_PID=$!

for i in $(seq 1 90); do
  if curl -s http://127.0.0.1:8080/health >/dev/null 2>&1; then
    echo "FastAPI Gateway is ready!"
    break
  fi
  sleep 2
done

echo "Starting Streamlit UI on 0.0.0.0:8501..."
exec /home/j7805/agentic_rag_venv/bin/streamlit run /mnt/d/Agentic-RAG-MCP-Engine/ui/app.py \
  --server.address 0.0.0.0 \
  --server.port 8501 \
  --server.headless true
