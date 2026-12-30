# InferenceLab — writeup (blog post draft)

> Fill this in at B11. Target: ~1200–1500 words, 5 findings, 3 plots, honest limitations.

## Title
**What I learned serving Qwen2.5-1.5B on a free T4: a reproducible study of throughput, latency, quality, and cost**

## The question
What is the best serving configuration for Qwen2.5-1.5B-Instruct on a T4 (16 GB) under a
p99 TTFT SLO — and what does each optimization cost in quality and dollars?

## Setup (one paragraph)
Hardware, engine versions, workload (256 in / 128 out, fixed, ignore_eos, temp 0),
concurrency sweep 1→96, three measurement tools, quality proxies.

## Finding 1 — the knee
_(throughput vs concurrency; where p99 TTFT breaks; goodput under the SLO)_

## Finding 2 — quantization
_(AWQ vs FP16: tok/s, VRAM, PPL, lm-eval; the quality table is the deliverable)_

## Finding 3 — speculative decoding crossover
_(wins at low QPS, loses at high QPS — publish the crossover, not just the speedup)_

## Finding 4 — prefix caching
_(shared 1k-token prefix: TTFT cold vs warm; vLLM APC vs SGLang RadixAttention)_

## Finding 5 — cost
_($/1M output tokens from measured throughput; the router policy)_

## What I'd do next
_(the 3 things you'd test with more GPU: 1000-concurrent, FP8 on H100, disaggregation)_

## Limitations
_(free T4, shared 2 vCPU, SM 7.5 no FP8/Marlin, concurrency capped at 96)_

## Reproduce
_(link to README commands)_
