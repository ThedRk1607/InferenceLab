#!/bin/bash
# ============================================================
# InferenceLab · 08_guidellm.sh — third measurement tool (GuideLLM)
# Cross-checks the sweep with an independent, SLO-aware rate sweep.
# CLI flags drift between GuideLLM versions — check `guidellm benchmark run --help`
# and pin the version in colab/versions.txt.
# Usage: bash colab/08_guidellm.sh Qwen/Qwen2.5-1.5B-Instruct fp16
# ============================================================
set -e
MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
TAG="${2:-fp16}"
pip install -q guidellm
guidellm benchmark run \
  --target "http://localhost:8000/v1" \
  --model "$MODEL" \
  --rate-type sweep \
  --max-seconds 120 \
  --data-type synthetic \
  --data-prompt 256 \
  --data-output 128 \
  --output-path "results/guidellm_${TAG}.json"
echo "=== guidellm done: results/guidellm_${TAG}.json ==="
