# RESULTS — InferenceLab 2-day sprint

> Fill this in as you go. Every number must come from a file in `results/`.

## The question
What is the best serving configuration for Qwen2.5-1.5B-Instruct on a free-tier
T4 (16 GB) under a latency constraint — and can every number be reproduced?

## Setup
- Hardware: NVIDIA T4 16 GB (Colab free), SM 7.5 (Turing)
- Engine: vLLM ___ (see colab/versions.txt)
- Workload: random prompts, input 256 tok / output 128 tok, `ignore_eos`, temperature 0
- Sweep: closed-loop concurrency 1 → 96, 10–320 requests per point

## Finding 1 — the knee
| concurrency | output tok/s | TTFT p50 | TTFT p99 | ITL p99 |
|---|---|---|---|---|
| 1 | | | | |
| 4 | | | | |
| 16 | | | | |
| 32 | | | | |
| 64 | | | | |
| 96 | | | | |

**Knee ≈ c=___** — beyond it, p99 TTFT degrades faster than throughput grows.
Preemption check: `num_requests_waiting` / `gpu_cache_usage_perc` from
`results/metrics_fp16.csv` → ___

## Finding 2 — quantization (AWQ INT4 vs FP16)
| | FP16 | AWQ INT4 | Δ |
|---|---|---|---|
| output tok/s @ knee | | | |
| TTFT p99 @ knee (ms) | | | |
| peak VRAM (GB) | | | |
| wikitext-2 PPL | | | |

**One sentence:** ___

## Finding 3 — cross-check (async client vs `vllm bench serve`)
| concurrency | bench tok/s | client tok/s | bench TTFT p99 | client TTFT p99 |
|---|---|---|---|---|
| 1 | | | | |
| 16 | | | | |
| 64 | | | | |

**Agreement / disagreement:** ___

## Finding 4 — speculative decoding crossover (optional)
| concurrency | FP16 tok/s | spec tok/s | ratio |
|---|---|---|---|
| 1 | | | |
| 4 | | | |
| 16 | | | |
| 64 | | | |

**Crossover at c≈___** — spec wins below, loses above (compute saturation).

## Cost per 1M output tokens
`$0.53/hr ÷ (measured tok/s × 3600) × 1M = $___` (T4 published rate; state the source)

## Limitations (honest)
- Free T4: concurrency capped at 96, no 1000-concurrent run
- Client and server share 2 vCPUs on Colab — client overhead is inside the numbers
- SM 7.5: AWQ runs dequant-to-FP16 path; no Marlin int4, no FP8 tensor cores
- ___

## Reproduce
```bash
bash colab/00_env_setup.sh
bash colab/01_serve_vllm.sh &
bash colab/02_sweep_vllm_bench.sh Qwen/Qwen2.5-1.5B-Instruct fp16
python colab/03_async_client.py --model Qwen/Qwen2.5-1.5B-Instruct --tag fp16
python colab/05_ppl_quality.py --model Qwen/Qwen2.5-1.5B-Instruct --tag fp16
python colab/07_plots.py
```
