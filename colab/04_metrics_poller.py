import os
"""
InferenceLab · 04_metrics_poller.py — scrape vLLM's /metrics during sweeps.
Proves we never measured at the preemption point (checklist item).

Usage (background cell, start before a sweep, stop with the interrupt button):
  import threading, colab_04   # or paste this file as a cell
  stop = threading.Event()
  threading.Thread(target=poll, args=("http://localhost:8000", "results/metrics_fp16.csv", stop), daemon=True).start()
  # ... run sweep ...
  stop.set()
"""
import re, time, csv, urllib.request

METRICS = {
    "num_requests_running": r"vllm:num_requests_running ([\d.]+)",
    "num_requests_waiting": r"vllm:num_requests_waiting ([\d.]+)",
    "gpu_cache_usage_perc": r"vllm:gpu_cache_usage_perc ([\d.]+)",
    "prompt_tokens_total":  r"vllm:prompt_tokens_total ([\d.]+)",
    "generation_tokens_total": r"vllm:generation_tokens_total ([\d.]+)",
    "preempted_total": r"vllm:num_preemptions_total ([\d.]+)",
}

def poll(base_url, out_csv, stop_event, interval=2.0):
    import os as _os; _os.makedirs("results", exist_ok=True)
    rows, errs = [0], [0]
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + list(METRICS))
        while not stop_event.is_set():
            try:
                txt = urllib.request.urlopen(base_url + "/metrics", timeout=5).read().decode()
                row = [time.time()]
                for name, pat in METRICS.items():
                    m = re.search(pat, txt)
                    row.append(float(m.group(1)) if m else "")
                w.writerow(row)
                rows[0] += 1
            except Exception as e:
                errs[0] += 1
                if errs[0] == 1:
                    print(f"poll failing ({type(e).__name__}) — will stay quiet, count only")
            time.sleep(interval)
    print(f"poller stopped -> {out_csv} | {len(rows)-1} samples | {errs[0]} failed polls")
