#!/bin/bash
# ============================================================
# InferenceLab · 09_lm_eval.sh — task-accuracy quality proxy (lm-eval)
# Runs the same 3 multiple-choice tasks on FP16 and AWQ checkpoints.
# Usage: bash colab/09_lm_eval.sh Qwen/Qwen2.5-1.5B-Instruct fp16
# ============================================================
set -e
MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
TAG="${2:-fp16}"
pip install -q lm-eval
lm_eval --model vllm \
  --model_args "pretrained=${MODEL},dtype=auto,gpu_memory_utilization=0.85,max_model_len=2048" \
  --tasks hellaswag,arc_easy,winogrande \
  --batch_size 8 \
  --limit 200 \
  --output_path "results/lm_eval_${TAG}"
echo "=== lm-eval done: results/lm_eval_${TAG} ==="
