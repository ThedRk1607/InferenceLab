#!/bin/bash
# ============================================================
# InferenceLab · 01_serve_vllm.sh — start the vLLM OpenAI server
# Usage:  MODEL=Qwen/Qwen2.5-1.5B-Instruct bash colab/01_serve_vllm.sh
#         (AWQ variant: MODEL=Qwen/Qwen2.5-1.5B-Instruct-AWQ QUANT=awq bash colab/01_serve_vllm.sh)
# On Colab run inside a cell as:  !nohup bash colab/01_serve_vllm.sh > server.log 2>&1 &
# ============================================================
set -e
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
QUANT="${QUANT:-}"
EXTRA=""
[ -n "$QUANT" ] && EXTRA="--quantization $QUANT"
# T4 tuning: cap context so KV headroom stays high; 0.90 utilization
exec vllm serve "$MODEL" \
  --port 8000 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.90 \
  --disable-log-requests \
  $EXTRA
