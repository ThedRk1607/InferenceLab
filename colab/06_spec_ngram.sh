#!/bin/bash
# ============================================================
# InferenceLab · 06_spec_ngram.sh — speculative decoding (n-gram, zero extra VRAM)
# The finding is the CROSSOVER, not the speedup: spec decode wins at low QPS,
# and typically loses when the GPU is compute-saturated. We publish both sides.
# Usage: restart server with SPEC=1 (see runbook), then:
#   bash colab/06_spec_ngram.sh Qwen/Qwen2.5-1.5B-Instruct spec
# ============================================================
set -e
MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
TAG="${2:-spec}"
for C in 1 4 16 64; do
  N=$(( C * 10 )); [ $N -gt 200 ] && N=200
  echo "=== spec-decode ngram concurrency=$C ==="
  $BENCH \
    --backend openai-chat --base-url http://localhost:8000/v1 --endpoint /v1/chat/completions \
    --model "$MODEL" --tokenizer "$MODEL" \
    --dataset-name random --random-input-len 256 --random-output-len 128 \
    --num-prompts $N --max-concurrency $C \
    --ignore-eos \
    --percentile-metrics ttft,itl,tpot,e2el \
    --result-dir results --result-file "bench_${TAG}_c${C}.json"
done
echo "=== spec sweep done — compare against bench_${TAG//spec/fp16}_c*.json for the crossover ==="
