#!/bin/bash
# ============================================================
# InferenceLab · 02_sweep_vllm_bench.sh — official sweep (tool #1)
# Closed-loop concurrency sweep with fixed token lengths.
# Usage:  bash colab/02_sweep_vllm_bench.sh Qwen/Qwen2.5-1.5B-Instruct fp16
# ============================================================
set -e
MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
TAG="${2:-fp16}"
ISL=256; OSL=128
mkdir -p results
# fast-fail if the server is not up (don't burn 10 min in the ready-check)
if ! curl -s -m 3 http://localhost:8000/health >/dev/null; then
  echo "ERROR: vLLM server not reachable on :8000 — start it and wait for SERVER UP first."
  exit 1
fi
# detect the working bench entry point for this vLLM install
if vllm bench serve --help >/dev/null 2>&1; then
  BENCH="vllm bench serve"
elif python3 -m vllm bench serve --help >/dev/null 2>&1; then
  BENCH="python3 -m vllm bench serve"
else
  BENCH="python3 -m vllm.entrypoints.cli.main bench serve"
fi
echo "bench entry point: $BENCH"

for C in 1 2 4 8 16 32 64 96; do
  N=$(( C * 10 )); [ $N -gt 320 ] && N=320
  echo "=== $TAG concurrency=$C num_prompts=$N ==="
  $BENCH \
    --backend openai-chat \
    --base-url http://localhost:8000 --endpoint /v1/chat/completions \
    --model "$MODEL" --tokenizer "$MODEL" \
    --dataset-name random --random-input-len $ISL --random-output-len $OSL \
    --num-prompts $N --max-concurrency $C \
    --ignore-eos \
    --percentile-metrics ttft,itl,tpot,e2el \
    --result-dir results --result-file "bench_${TAG}_c${C}.json"
done
python - "$TAG" <<'PY'
import json, glob, sys
tag = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"results/bench_{tag}_c*.json")):
    d = json.load(open(f))
    rows.append({
        "tag": tag,
        "concurrency": d.get("max_concurrency", d.get("concurrency")),
        "request_throughput": d.get("request_throughput"),
        "output_throughput": d.get("output_throughput"),
        "median_ttft_ms": d.get("median_ttft_ms"),
        "p99_ttft_ms": d.get("p99_ttft_ms"),
        "median_itl_ms": d.get("median_itl_ms"),
        "p99_itl_ms": d.get("p99_itl_ms"),
        "duration": d.get("duration"),
    })
json.dump(rows, open(f"results/summary_bench_{tag}.json", "w"), indent=2)
print(json.dumps(rows, indent=2))
PY
echo "=== sweep done: results/summary_bench_${TAG}.json ==="
