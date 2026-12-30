"""
InferenceLab · 13_cost_model.py — unit economics from measured throughput.

cost per 1M output tokens = gpu_hourly_usd / (output_tps * 3600) * 1e6
Also reports goodput under a p99 TTFT SLO and the cost at that goodput.

Usage: python colab/13_cost_model.py --gpu-rate 0.53 --slo-ttft-ms 2000
"""
import argparse
import glob
import json
import os

from harness_utils import cost_per_million_tokens, goodput


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-rate", type=float, default=0.53,
                    help="USD per GPU-hour (state your source in the writeup)")
    ap.add_argument("--slo-ttft-ms", type=float, default=2000.0)
    args = ap.parse_args()

    out = []
    for f in sorted(glob.glob("results/summary_bench_*.json")):
        rows = json.load(open(f))
        tag = os.path.basename(f).replace("summary_bench_", "").replace(".json", "")
        for r in rows:
            tps = r.get("output_throughput") or 0
            r["cost_per_1m_output_usd"] = (
                round(cost_per_million_tokens(tps, args.gpu_rate), 3) if tps else None
            )
        gp = goodput(rows, args.slo_ttft_ms)
        out.append({
            "tag": tag,
            "gpu_rate_usd_per_hr": args.gpu_rate,
            "slo_ttft_ms": args.slo_ttft_ms,
            "goodput_tps": gp,
            "cost_per_1m_at_goodput_usd": (
                round(cost_per_million_tokens(gp, args.gpu_rate), 3) if gp else None
            ),
            "rows": rows,
        })

    os.makedirs("analysis", exist_ok=True)
    json.dump(out, open("analysis/cost_model.json", "w"), indent=2)
    lines = ["# Cost model", "",
             f"GPU rate: ${args.gpu_rate}/hr · SLO: p99 TTFT <= {args.slo_ttft_ms} ms", ""]
    for o in out:
        lines.append(f"## {o['tag']}")
        lines.append(f"- goodput: {o['goodput_tps']} tok/s")
        lines.append(f"- cost per 1M output tokens at goodput: ${o['cost_per_1m_at_goodput_usd']}")
        lines.append("")
    open("analysis/cost_model.md", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
