"""
InferenceLab · 03_async_client.py — independent cross-check client (tool #2)

Measures TTFT and per-token ITL directly from the streaming API so the
official `vllm bench serve` numbers can be challenged. Same machine handicap
applies to both tools, so cross-comparison stays valid.

Usage:
  python colab/03_async_client.py --model Qwen/Qwen2.5-1.5B-Instruct \
      --concurrency 16 --num-requests 64 --tag fp16
"""
import argparse, asyncio, json, random, time
from openai import AsyncOpenAI

WORDS = ("the quick brown fox jumps over lazy dog while bright clouds drift across "
         "quiet mountains and small rivers carry leaves past an old stone bridge under "
         "falling autumn light as distant birds circle slowly above tall green trees").split()

def make_prompt(isl_tokens: int) -> str:
    # ~1.3 words per token for English; overshoot then trim client-side via ISL approx
    return " ".join(random.choice(WORDS) for _ in range(int(isl_tokens / 1.3)))

async def one_request(client, model, prompt, max_tokens):
    t0 = time.perf_counter()
    first_tok = None
    itls = []
    last = t0
    n_tok = 0
    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.0,
        stream=True,
        extra_body={"ignore_eos": True, "min_tokens": max_tokens},
    )
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content is not None:
            now = time.perf_counter()
            if first_tok is None:
                first_tok = now
            else:
                itls.append((now - last) * 1000)
            last = now
            n_tok += 1
    e2e = (time.perf_counter() - t0) * 1000
    return {"ttft_ms": (first_tok - t0) * 1000, "itls": itls, "e2e_ms": e2e, "n_tok": n_tok}

def pct(xs, p):
    xs = sorted(xs)
    return xs[min(int(len(xs) * p / 100), len(xs) - 1)] if xs else None

async def sweep(args):
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=600)
    out = []
    for c in args.concurrency:
        sem = asyncio.Semaphore(c)
        prompt = make_prompt(args.input_len)
        async def bounded():
            async with sem:
                return await one_request(client, args.model, prompt, args.output_len)
        t0 = time.perf_counter()
        rs = await asyncio.gather(*[bounded() for _ in range(args.num_requests)])
        wall = time.perf_counter() - t0
        ttfts = [r["ttft_ms"] for r in rs]
        all_itls = [x for r in rs for x in r["itls"]]
        req_itl_means = [sum(r["itls"]) / len(r["itls"]) for r in rs if r["itls"]]
        row = {
            "tool": "async_client", "tag": args.tag, "concurrency": c,
            "num_requests": args.num_requests, "wall_s": round(wall, 2),
            "output_throughput_tps": round(sum(r["n_tok"] for r in rs) / wall, 1),
            "ttft_p50_ms": round(pct(ttfts, 50), 1), "ttft_p95_ms": round(pct(ttfts, 95), 1),
            "ttft_p99_ms": round(pct(ttfts, 99), 1),
            "itl_p50_ms": round(pct(all_itls, 50), 1), "itl_p99_ms": round(pct(all_itls, 99), 1),
            "req_itl_mean_p99_ms": round(pct(req_itl_means, 99), 1),
        }
        out.append(row)
        print(json.dumps(row))
    path = f"results/client_{args.tag}.json"
    json.dump(out, open(path, "w"), indent=2)
    print(f"saved {path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 96])
    p.add_argument("--num-requests", type=int, default=64)
    p.add_argument("--input-len", type=int, default=256)
    p.add_argument("--output-len", type=int, default=128)
    p.add_argument("--tag", default="fp16")
    asyncio.run(sweep(p.parse_args()))
