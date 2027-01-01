#!/bin/bash
# ============================================================
# InferenceLab · 01_serve_vllm.sh — start the vLLM OpenAI server
# Usage:  MODEL=Qwen/Qwen2.5-1.5B-Instruct bash colab/01_serve_vllm.sh
#         (AWQ variant: MODEL=Qwen/Qwen2.5-1.5B-Instruct-AWQ QUANT=awq bash colab/01_serve_vllm.sh)
# ENFORCE_EAGER: default 1 (on). vLLM V1's torch.compile + CUDA-graph decode path
#   crashes on T4 (SM 7.5, no FlashAttention) at ~16 concurrent sequences.
#   Eager mode = stable on Turing at some decode-speed cost — we measure that cost.
#   Override:  ENFORCE_EAGER=0 bash colab/01_serve_vllm.sh
# MAX_NUM_SEQS: cap concurrent sequences in the engine (default 16).
#   Rationale: uncapped admission collapsed the engine at ~c8 on 2-vCPU Kaggle.
#   Override:  MAX_NUM_SEQS=256 bash colab/01_serve_vllm.sh
# On Colab run inside a cell as:  !nohup bash colab/01_serve_vllm.sh > server.log 2>&1 &
# ============================================================
set -e
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
QUANT="${QUANT:-}"
EXTRA=""
[ -n "$QUANT" ] && EXTRA="--quantization $QUANT"
EAGER_FLAG=""
[ "${ENFORCE_EAGER:-1}" = "1" ] && EAGER_FLAG="--enforce-eager"
# T4 tuning: cap context so KV headroom stays high; 0.90 utilization
# reduce allocator fragmentation (recommended by the OOM message itself)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Even with --enforce-eager, vLLM 0.11 torch.compiles the attention-metadata builder
# (gpu_model_runner._prepare_inputs -> builder.build) with inductor CUDA-graph trees.
# On T4 (SM 7.5) that allocator asserts:
#   RuntimeError: Expected curr_block->next == nullptr to be true, but got false
# Disabling torch.compile makes every compiled helper run eagerly -> no graph trees.
export TORCH_COMPILE_DISABLE=1
exec vllm serve "$MODEL" \
  --port 8000 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs "${MAX_NUM_SEQS:-16}" \
  $EAGER_FLAG \
  --disable-log-requests \
  $EXTRA
