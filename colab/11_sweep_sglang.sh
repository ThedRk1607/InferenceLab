#!/bin/bash
# ============================================================
# InferenceLab · 11_sweep_sglang.sh — same sweep, SGLang endpoint (:30000)
# Uses the same vllm bench serve client so the engine is the only variable.
# Usage: bash colab/11_sweep_sglang.sh Qwen/Qwen2.5-1.5B-Instruct sglang
# ============================================================
set -e
MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
TAG="${2:-sglang}"
for C in 1 2 4 8 16 32 64 96; do
  N=$(( C * 10 )); [ $N -gt 320 ] && N=320
  echo "=== $TAG concurrency=$C num_prompts=$N ==="
  $BENCH \
    --backend openai-chat \
    --base-url http://localhost:30000/v1 --endpoint /v1/chat/completions \
    --model "$MODEL" --tokenizer "$MODEL" \
    --dataset-name random --random-input-len 256 --random-output-len 128 \
    --num-prompts $N --max-concurrency $C \
    --ignore-eos \
    --percentile-metrics ttft,itl,tpot,e2el \
    --result-dir results --result-file "bench_${TAG}_c${C}.json"
done
echo "=== sglang sweep done ==="
