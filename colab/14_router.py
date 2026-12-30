"""
InferenceLab · 14_router.py — cost/latency/quality router.

Routes each request to a small or large backend by a simple complexity policy
and logs the chosen path + estimated cost per request.

Backends (OpenAI-compatible):
  small: Qwen2.5-0.5B-Instruct  on :8001
  large: Qwen2.5-1.5B-Instruct  on :8002

Usage:
  python colab/14_router.py --port 9000
  curl -s localhost:9000/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model":"router","messages":[{"role":"user","content":"hi"}]}'
"""
import argparse
import json
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

SMALL_URL = "http://localhost:8001/v1"
LARGE_URL = "http://localhost:8002/v1"
# Fill these from 13_cost_model.py output (USD per 1M output tokens).
PRICE_PER_1M_OUTPUT = {"small": 0.05, "large": 0.14}

app = FastAPI(title="InferenceLab router")


def choose(prompt: str) -> str:
    words = len(prompt.split())
    hard = any(k in prompt.lower() for k in
               ("prove", "derive", "algorithm", "code", "debug", "step by step"))
    return "large" if words > 120 or hard else "small"


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    prompt = " ".join(m.get("content", "") for m in body.get("messages", []))
    path = choose(prompt)
    url = (LARGE_URL if path == "large" else SMALL_URL) + "/chat/completions"
    async with httpx.AsyncClient(timeout=600) as client:
        r = await client.post(url, json=body)
    data = r.json()
    usage = data.get("usage", {})
    out_tokens = usage.get("completion_tokens", 0)
    cost = out_tokens / 1e6 * PRICE_PER_1M_OUTPUT[path]
    with open("results/router_log.jsonl", "a") as f:
        f.write(json.dumps({"ts": time.time(), "path": path,
                            "out_tokens": out_tokens, "cost_usd": cost}) + "\n")
    return JSONResponse(data, status_code=r.status_code)


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9000)
    args = ap.parse_args()
    uvicorn.run(app, host="0.0.0.0", port=args.port)
