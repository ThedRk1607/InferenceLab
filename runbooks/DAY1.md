# DAY 1 — tonight (~3.5 h): FP16 baseline + full sweep + cross-check

> Rule: every cell below assumes you cloned the repo on Colab:
> `!git clone https://github.com/<you>/InferenceLab.git && cd InferenceLab`
> Commit + push results to GitHub **before** the Colab session dies.

## Session A — env + server up (30 min)
1. Colab → Runtime → T4 GPU.
2. Cell 1: `!git clone https://github.com/<you>/InferenceLab.git && cd InferenceLab`
3. Cell 2: `!bash colab/00_env_setup.sh` (~6 min, versions land in colab/versions.txt)
4. Cell 3: `!nohup bash colab/01_serve_vllm.sh > server.log 2>&1 &`
5. Cell 4 (poll until ready, ~2-3 min incl. model download):
   ```python
   import time, urllib.request
   for i in range(60):
       try:
           urllib.request.urlopen("http://localhost:8000/health", timeout=2).read(); print("SERVER UP"); break
       except Exception: time.sleep(5)
   ```
6. Smoke test cell: one streaming chat completion via `03_async_client.py` with
   `--concurrency 1 --num-requests 1`.

**If the server dies:** `!tail -30 server.log` — 90% of the time it's OOM on
`--gpu-memory-utilization`; drop to 0.85. If `awq_marlin`/kernel errors on the AWQ
variant later: restart server with `QUANT=awq` (README of 01 script shows how).

## Session B — the sweep (45–60 min)
7. Cell: start the metrics poller (paste 04 as a cell):
   ```python
   import threading; stop = threading.Event()
   import importlib.util; spec = importlib.util.spec_from_file_location("m", "colab/04_metrics_poller.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
   threading.Thread(target=m.poll, args=("http://localhost:8000","results/metrics_fp16.csv",stop), daemon=True).start()
   ```
8. Cell: `!bash colab/02_sweep_vllm_bench.sh Qwen/Qwen2.5-1.5B-Instruct fp16`
   → 8 runs (c=1…96), ~4-6 min each worst case. **Watch the poller CSV for
   `num_requests_waiting` climbing at c=64/96 — that's preemption; the runbook
   decision from the roadmap says we note it, and report the knee, not the collapse.**
9. Cell: `stop.set()`
10. Cell: `!python colab/03_async_client.py --model Qwen/Qwen2.5-1.5B-Instruct --tag fp16`
    → tool #2 numbers for the cross-check table.
11. Cell: `!git add -A && !git commit -m "day1: fp16 baseline sweep + cross-check" && push`
    (in Colab use the terminal: configure git user first).
    **Or** download `results/` and commit from your Mac — safer.

## Session C — AWQ arm (60–75 min) *cut this first if it's past midnight*
12. Restart runtime (frees VRAM). Repeat Session A with:
    `!MODEL=Qwen/Qwen2.5-1.5B-Instruct-AWQ QUANT=awq nohup bash colab/01_serve_vllm.sh > server_awq.log 2>&1 &`
    (if that HF repo 404s: fallback = `Qwen/Qwen2.5-7B-Instruct-AWQ` — a different,
    still-valid story: "7B-class INT4 on a free T4". Note it in RESULTS.md.)
13. Sweep: `!bash colab/02_sweep_vllm_bench.sh Qwen/Qwen2.5-1.5B-Instruct-AWQ awq`
14. Client cross-check: `--model ...-AWQ --tag awq`
15. Commit + push again. **Day 1 done state: both arms swept, both cross-checked.**

## Decision points (from the roadmap)
| If | Then |
|---|---|
| TTFT spikes + queue grows before c=96 | Preempting. Note the concurrency where it starts; keep the run (we report the knee). |
| Client numbers ≫ bench numbers | Good — that's a finding about client-side overhead on shared machines. Document, don't hide. |
| AWQ checkpoint missing on HF | Use the 7B-AWQ fallback; story stays honest. |
| Colab disconnects | Everything is in results/ or re-run costs ≤ 6 min. That's why scripts exist. |
