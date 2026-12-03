#!/usr/bin/env bash
set -euo pipefail

echo "[1/3] Installing Docker Engine and Compose plugin inside WSL2 (stored on D:\\WSL)..."
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-v2

echo "[2/3] Enabling Docker service and adding $USER to docker group..."
sudo usermod -aG docker "$USER"
sudo systemctl enable --now docker

echo "[3/3] Starting Qdrant container via docker compose..."
cd /mnt/d/Agentic-RAG-MCP-Engine
sudo docker compose up -d qdrant
sudo docker ps --filter "name=agentic_rag_qdrant"
echo "Done! If running docker without sudo in a new shell, run 'newgrp docker' or restart WSL."
