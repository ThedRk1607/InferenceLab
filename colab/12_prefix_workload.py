import os
"""
InferenceLab · 12_prefix_workload.py — prefix-caching experiment.

Workload: a shared system prompt (~1024 tokens) + a unique short question.
Measures TTFT for the first (cold) request and the following (warm) requests.
Run against vLLM (:8000) and SGLang (:30000); run once with prefix caching
disabled to get the baseline.

Usage:
  python colab/12_prefix_workload.py --model Qwen/Qwen2.5-1.5B-Instruct \
      --base-url http://localhost:8000/v1 --tag vllm_apc_on --requests 8
"""
import argparse
import asyncio
import json
import time

from openai import AsyncOpenAI

from harness_utils import make_prompt, percentile

SHARED_PREFIX = make_prompt(1024, seed=42)


async def one(client, model, prompt, max_tokens):
    t0 = time.perf_counter()
    first = None
    stream = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SHARED_PREFIX},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.0,
        stream=True,
        extra_body={"ignore_eos": True, "min_tokens": max_tokens},
    )
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content is not None:
            if first is None:
                first = time.perf_counter()
    return (first - t0) * 1000


async def main(args):
    os.makedirs("results", exist_ok=True)
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=600)
    ttfts = []
    for i in range(args.requests):
        q = f"Question {i}: " + make_prompt(64, seed=1000 + i)
        ttfts.append(await one(client, args.model, q, args.output_len))
        print(f"req {i}: ttft={ttfts[-1]:.1f} ms")
    res = {
        "tag": args.tag,
        "base_url": args.base_url,
        "requests": args.requests,
        "ttft_cold_ms": round(ttfts[0], 1),
        "ttft_warm_p50_ms": round(percentile(ttfts[1:], 50), 1) if len(ttfts) > 1 else None,
        "ttft_warm_p99_ms": round(percentile(ttfts[1:], 99), 1) if len(ttfts) > 1 else None,
        "ttfts_ms": [round(x, 1) for x in ttfts],
    }
    json.dump(res, open(f"results/prefix_{args.tag}.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--tag", default="vllm_apc_on")
    p.add_argument("--requests", type=int, default=8)
    p.add_argument("--output-len", type=int, default=32)
    asyncio.run(main(p.parse_args()))
