"""
InferenceLab · 07_plots.py — knee-of-the-curve plots + final tables.
Reads results/bench_*.json, results/client_*.json, results/ppl_*.json.
Writes analysis/knee_curves.png and analysis/tables.md.

Usage: python colab/07_plots.py
"""
import json, glob, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

os.makedirs("analysis", exist_ok=True)

def load(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(pattern))]

# ---- per-tag sweep tables + knee plots ----
tags = {"fp16": "FP16", "awq": "AWQ INT4", "spec": "Spec-decode"}
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
any_data = False
md = ["# InferenceLab — generated tables\n"]

for tag, label in tags.items():
    rows = []
    for f in sorted(glob.glob(f"results/bench_{tag}_c*.json")):
        d = json.load(open(f))
        rows.append({
            "concurrency": d.get("max_concurrency", d.get("concurrency")),
            "output_tps": d.get("output_throughput"),
            "ttft_p50_ms": d.get("median_ttft_ms"),
            "ttft_p99_ms": d.get("p99_ttft_ms"),
            "itl_p50_ms": d.get("median_itl_ms"),
            "itl_p99_ms": d.get("p99_itl_ms"),
        })
    if not rows:
        continue
    any_data = True
    df = pd.DataFrame(rows).sort_values("concurrency")
    md.append(f"\n## {label} sweep\n\n" + df.to_markdown(index=False))
    axes[0].plot(df.concurrency, df.output_tps, marker="o", label=label)
    axes[1].plot(df.concurrency, df.ttft_p99_ms, marker="o", label=label)
    axes[2].plot(df.concurrency, df.itl_p99_ms, marker="o", label=label)

if any_data:
    for ax, (ylab, title) in zip(axes, [("output tok/s", "Throughput vs concurrency (knee)"),
                                        ("p99 TTFT ms", "Tail time-to-first-token"),
                                        ("p99 ITL ms", "Tail inter-token latency")]):
        ax.set_xlabel("concurrency"); ax.set_ylabel(ylab); ax.set_title(title)
        ax.grid(alpha=.3); ax.legend()
    fig.tight_layout()
    fig.savefig("analysis/knee_curves.png", dpi=150)
    print("wrote analysis/knee_curves.png")

# ---- cross-check client tables ----
for f in sorted(glob.glob("results/client_*.json")):
    rows = json.load(open(f))
    if not rows:
        continue
    df = pd.DataFrame(rows)
    tag = rows[0].get("tag", "x")
    md.append(f"\n## Async client cross-check — {tag}\n\n" + df.to_markdown(index=False))
    print(f"\nclient cross-check [{tag}]\n", df.to_string(index=False))

# ---- quality proxy ----
ppl = load("results/ppl_*.json")
if ppl:
    df = pd.DataFrame(ppl)
    md.append("\n## Quality proxy (wikitext-2 PPL)\n\n" + df.to_markdown(index=False))
    print("\nquality proxy\n", df.to_string(index=False))

open("analysis/tables.md", "w").write("\n".join(md))
print("wrote analysis/tables.md")
