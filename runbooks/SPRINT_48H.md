# SPRINT_48H — the 48-hour quality sprint

**Rules of the sprint**
1. Every block ends with a commit + push. Colab dies → you lose at most one block.
2. No experiment is cut. If a block overruns, steal from sleep, not from the block.
3. Kill the server with `!pkill -f "[v]llm serve"` (wait 5 s) to switch configs — do NOT
   restart the runtime unless GPU memory is stuck (a restart costs ~7 min of reinstall).
4. Paste every error to me immediately — don't debug alone for more than 10 minutes.

**T0 = now (17:30 IST).** Times are targets, not promises.

| Block | Time (IST) | What | Scripts | Done when |
|---|---|---|---|---|
| B0 | 17:30–18:15 | Colab T4 · clone · env · server up · smoke | 00, 01 | `/health` returns 200 |
| B1 | 18:15–19:15 | **E1** FP16 sweep c=1→96 + metrics poller + async client | 02, 03, 04 | `summary_bench_fp16.json`, `client_fp16.json`, `metrics_fp16.csv` |
| B2 | 19:15–20:00 | **E1** GuideLLM cross-check (tool #3) | 08 | `guidellm_fp16.json` |
| B3 | 20:00–21:00 | **E2** AWQ sweep + async client | 01 (QUANT=awq), 02, 03 | `summary_bench_awq.json`, `client_awq.json` |
| B4 | 21:00–22:00 | **E2** PPL: FP16 + AWQ | 05 | `ppl_fp16.json`, `ppl_awq.json` |
| B5 | 22:00–23:30 | **E2** lm-eval: FP16 + AWQ | 09 | `lm_eval_fp16/`, `lm_eval_awq/` |
| B6 | 23:30–00:30 | **E3** spec-decode crossover | 06 | `bench_spec_c*.json` |
| B7 | 00:30–01:30 | **E4** prefix caching: vLLM on vs off | 12 | `prefix_vllm_apc_on.json`, `prefix_vllm_apc_off.json` |
| SLEEP | 01:30–06:30 | 5 h — non-negotiable | | |
| B8 | 06:30–08:00 | **E5** SGLang: deploy + sweep + prefix workload | 10, 11, 12 | `bench_sglang_c*.json`, `prefix_sglang.json` |
| B9 | 08:00–09:00 | **E6** cost model + router | 13, 14 | `cost_model.md`, `router_log.jsonl` |
| B10 | 09:00–11:00 | analysis: plots, tables, stats | 07 | `knee_curves.png`, `tables.md` |
| B11 | 11:00–13:00 | writeup: README, RESULTS, WRITEUP | | all placeholders filled |
| B12 | 13:00–14:00 | publish: commit, push, LinkedIn, resume bullets | | repo public + post live |
| BUFFER | 14:00–17:30 | re-runs, fixes, source notes | | |

---

## B0 — env + server (45 min)

```python
!git clone https://github.com/ThedRk1607/InferenceLab.git
%cd InferenceLab
```
```python
!bash colab/00_env_setup.sh
```
```python
!nohup bash colab/01_serve_vllm.sh > server.log 2>&1 &
```
```python
import time, urllib.request
for i in range(60):
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=2).read()
        print("SERVER UP"); break
    except Exception:
        time.sleep(5)
else:
    print("not up — run: !tail -30 server.log")
```
Smoke test:
```python
!python colab/03_async_client.py --model Qwen/Qwen2.5-1.5B-Instruct --concurrency 1 --num-requests 1 --tag smoke
```

## B1 — E1 FP16 sweep + cross-check (60 min)

```python
import threading, importlib.util
spec = importlib.util.spec_from_file_location("m", "colab/04_metrics_poller.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
stop = threading.Event()
threading.Thread(target=m.poll, args=("http://localhost:8000", "results/metrics_fp16.csv", stop), daemon=True).start()
```
```python
!bash colab/02_sweep_vllm_bench.sh Qwen/Qwen2.5-1.5B-Instruct fp16
```
```python
stop.set()
```
```python
!python colab/03_async_client.py --model Qwen/Qwen2.5-1.5B-Instruct --tag fp16
```
Commit: `!git add -A && !git commit -m "E1: fp16 sweep + cross-check" && !git push`

## B2 — GuideLLM cross-check (45 min)

```python
!bash colab/08_guidellm.sh Qwen/Qwen2.5-1.5B-Instruct fp16
```
If the CLI flags differ: `!guidellm benchmark run --help` and adapt — note the version.

## B3 — E2 AWQ arm (60 min)

```python
!pkill -f "[v]llm serve"; import time; time.sleep(5)
```
```python
!MODEL=Qwen/Qwen2.5-1.5B-Instruct-AWQ QUANT=awq nohup bash colab/01_serve_vllm.sh > server_awq.log 2>&1 &
```
Wait for `/health` (same loop as B0), then:
```python
!bash colab/02_sweep_vllm_bench.sh Qwen/Qwen2.5-1.5B-Instruct-AWQ awq
!python colab/03_async_client.py --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --tag awq
```
If the AWQ repo 404s → fallback `Qwen/Qwen2.5-7B-Instruct-AWQ` (note it in RESULTS.md).

## B4 — PPL quality (60 min)

```python
!pkill -f "[v]llm serve"; import time; time.sleep(5)
!pip install -q datasets
!python colab/05_ppl_quality.py --model Qwen/Qwen2.5-1.5B-Instruct --tag fp16
!python colab/05_ppl_quality.py --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --tag awq
```

## B5 — lm-eval quality (90 min)

```python
!bash colab/09_lm_eval.sh Qwen/Qwen2.5-1.5B-Instruct fp16
!bash colab/09_lm_eval.sh Qwen/Qwen2.5-1.5B-Instruct-AWQ awq
```

## B6 — E3 spec decode (60 min)

```python
!nohup vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000 --max-model-len 2048 \
  --gpu-memory-utilization 0.90 \
  --speculative-config '{"method": "ngram", "prompt_lookup_num_tokens": 5}' > server_spec.log 2>&1 &
```
Wait for `/health`, then:
```python
!bash colab/06_spec_ngram.sh Qwen/Qwen2.5-1.5B-Instruct spec
```
If the flag fights you for >15 min → skip and note it (bonus, not core).

## B7 — E4 prefix caching (60 min)

Server with prefix caching ON (vLLM V1 default):
```python
!python colab/12_prefix_workload.py --model Qwen/Qwen2.5-1.5B-Instruct --tag vllm_apc_on
```
Then OFF:
```python
!pkill -f "[v]llm serve"; import time; time.sleep(5)
!nohup vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000 --max-model-len 2048 \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching > server_nopc.log 2>&1 &
```
Wait for `/health`, then:
```python
!python colab/12_prefix_workload.py --model Qwen/Qwen2.5-1.5B-Instruct --tag vllm_apc_off
```

## B8 — E5 SGLang (90 min)

```python
!pkill -f "[v]llm serve"; import time; time.sleep(5)
!pip install -q sglang
!nohup bash colab/10_serve_sglang.sh > server_sglang.log 2>&1 &
```
Wait for `http://localhost:30000/health`, then:
```python
!bash colab/11_sweep_sglang.sh Qwen/Qwen2.5-1.5B-Instruct sglang
!python colab/12_prefix_workload.py --model Qwen/Qwen2.5-1.5B-Instruct \
    --base-url http://localhost:30000/v1 --tag sglang
```

## B9 — E6 cost model + router (60 min)

```python
!python colab/13_cost_model.py --gpu-rate 0.53 --slo-ttft-ms 2000
```
Router (two backends on one T4 — if OOM, run the demo with one backend and say so):
```python
!pkill -f "[v]llm serve"; import time; time.sleep(5)
!nohup vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8001 --max-model-len 2048 \
  --gpu-memory-utilization 0.40 > server_small.log 2>&1 &
!nohup vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8002 --max-model-len 2048 \
  --gpu-memory-utilization 0.40 > server_large.log 2>&1 &
```
Wait for both `/health`, then:
```python
!nohup python colab/14_router.py --port 9000 > router.log 2>&1 &
```
Send 2 test requests (one short → small, one long/code → large), then:
```python
!cat results/router_log.jsonl
```

## B10 — analysis (120 min)

```python
!python colab/07_plots.py
```
Then fill `RESULTS.md` and the README results table from `analysis/tables.md`.

## B11 — writeup (120 min)

Fill `WRITEUP.md` (blog post) and `README.md` TL;DR. Tick the checklist honestly.

## B12 — publish (60 min)

- `git add -A && git commit -m "results: full study" && git push`
- GitHub repo topics: `llm-inference, vllm, sglang, benchmarking, quantization, speculative-decoding, t4`
- LinkedIn post: 5 findings + link + one plot
- Resume bullet (see README "What this lets you say")
