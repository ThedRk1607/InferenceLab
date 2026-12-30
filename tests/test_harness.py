import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "colab"))

from harness_utils import (  # noqa: E402
    cost_per_million_tokens,
    goodput,
    make_prompt,
    percentile,
)


def test_percentile_basic():
    xs = [1, 2, 3, 4]
    assert percentile(xs, 50) == 2
    assert percentile(xs, 100) == 4
    assert percentile(xs, 0) == 1
    assert percentile([], 50) is None


def test_percentile_unsorted():
    assert percentile([4, 1, 3, 2], 50) == 2


def test_cost_per_million():
    # 1000 tok/s at $0.50/hr -> $0.1389 per 1M tokens
    assert abs(cost_per_million_tokens(1000, 0.50) - 0.138888) < 1e-4


def test_cost_raises():
    import pytest

    with pytest.raises(ValueError):
        cost_per_million_tokens(0, 0.5)


def test_make_prompt_deterministic():
    assert make_prompt(256, seed=1) == make_prompt(256, seed=1)
    assert make_prompt(256, seed=1) != make_prompt(256, seed=2)


def test_goodput():
    rows = [
        {"concurrency": 1, "output_throughput": 30, "p99_ttft_ms": 100},
        {"concurrency": 8, "output_throughput": 200, "p99_ttft_ms": 900},
        {"concurrency": 32, "output_throughput": 400, "p99_ttft_ms": 3000},
    ]
    assert goodput(rows, 1000) == 200
    assert goodput(rows, 50) == 0.0
