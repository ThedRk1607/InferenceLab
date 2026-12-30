"""InferenceLab · harness_utils.py — pure helpers shared by the harness scripts.

Dependency-free so they can be unit-tested on a laptop without a GPU.
"""
import math
import random

WORDS = (
    "the quick brown fox jumps over lazy dog while bright clouds drift across "
    "quiet mountains and small rivers carry leaves past an old stone bridge under "
    "falling autumn light as distant birds circle slowly above tall green trees"
).split()


def percentile(xs, p):
    """Nearest-rank percentile (p in 0..100). Returns None for empty input."""
    if not xs:
        return None
    xs = sorted(xs)
    k = math.ceil(p / 100 * len(xs)) - 1
    k = max(0, min(len(xs) - 1, k))
    return xs[k]


def cost_per_million_tokens(tokens_per_sec, gpu_hourly_usd):
    """$ per 1M output tokens at a measured throughput and a GPU price."""
    if tokens_per_sec <= 0:
        raise ValueError("tokens_per_sec must be > 0")
    return gpu_hourly_usd / (tokens_per_sec * 3600) * 1_000_000


def make_prompt(isl_tokens, seed=0):
    """Deterministic pseudo-random prompt of roughly isl_tokens tokens."""
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(int(isl_tokens / 1.3)))


def goodput(rows, slo_ttft_ms):
    """Highest output throughput among sweep points whose p99 TTFT meets the SLO."""
    ok = [r for r in rows if r.get("p99_ttft_ms") is not None and r["p99_ttft_ms"] <= slo_ttft_ms]
    return max((r.get("output_throughput", 0) for r in ok), default=0.0)
