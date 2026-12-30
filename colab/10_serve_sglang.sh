#!/bin/bash
# ============================================================
# InferenceLab · 10_serve_sglang.sh — engine #2 (SGLang), same model/hardware
# RadixAttention prefix reuse is on by default; --disable-radix-cache turns it off.
# Usage: bash colab/10_serve_sglang.sh
# ============================================================
set -e
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
exec python -m sglang.launch_server \
  --model-path "$MODEL" \
  --port 30000 \
  --mem-fraction-static 0.85 \
  --context-length 2048
