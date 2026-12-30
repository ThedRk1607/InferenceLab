# DAY 2 — (~6 h): quality proxy + spec-decode crossover + publish

## Session D — quality proxy (45 min)
1. Fresh T4 runtime, setup again (Session A steps 1–3, skip server this time — PPL
   runs in transformers, not vLLM). `pip install -q datasets`
2. `!pip install -q datasets && !python colab/05_ppl_quality.py --model Qwen/Qwen2.5-1.5B-Instruct --tag fp16`
3. `!python colab/05_ppl_quality.py --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --tag awq`
   (same 256 windows of 1024 tok — identical workload, that's the point)
4. **This table goes at the top of RESULTS.md.** Δ% PPL vs the throughput it buys
   is the sentence interviewers remember.

## Session E — spec-decode crossover (45 min)
5. Restart runtime → env setup → server with n-gram spec decode:
   `!nohup vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000 --max-model-len 2048 \
      --gpu-memory-utilization 0.90 --speculative-config '{"method": "ngram", "prompt_lookup_num_tokens": 5}' > server_spec.log 2>&1 &`
   (exact flag name depends on pinned vllm version — check `vllm serve --help`;
   on 0.11.x it's `--speculative-config` JSON. If the flag fights you after 15 min,
   SKIP E — it's a bonus, not the core.)
6. `!bash colab/06_spec_ngram.sh Qwen/Qwen2.5-1.5B-Instruct spec`
7. Crossover = the concurrency where spec tok/s drops below the FP16 line. One
   sentence + one plot panel. **Publishing a negative result is a credibility move.**

## Session F — analysis + publish (60–90 min)
8. `!python colab/07_plots.py` → analysis/knee_curves.png + tables.md
9. Commit results/ + analysis/ + runbooks/. On your Mac:
   - Fill README results table from analysis/tables.md
   - Compute cost/1M output tokens: `$0.53/hr ÷ (measured tok/s × 3600) × 1M`
   - Tick the 8-point checklist in README — honestly; a struck-through unticked
     item with an explanation reads better than a fake tick
   - Write RESULTS.md: 1-page story — question → method → 3 findings → limitations
10. Pin versions in README (colab/versions.txt has them).
11. LinkedIn/GitHub README badge optional; screenshot of knee_curves.png as repo hero image.

## Findings we EXPECT (so you can recognize/verify them — never fabricate)
- Throughput rises with concurrency then flattens (the knee) while p99 TTFT keeps climbing
- AWQ ≈ similar or better tok/s on T4 (memory-side win, dequant path), big VRAM saving,
  small PPL penalty — quantify both
- Spec-decode helps at c=1, likely hurts by c≥16 (compute saturation) → crossover documented
- Your async client vs vllm bench serve: small systematic gap, both tell the same shape
  — if shapes differ, THAT's the most interesting finding of the sprint

## Cut order if time runs short (protect the core)
1. First cut: Session E (spec-decode)
2. Then: client cross-check on AWQ arm (keep on FP16)
3. Never cut: FP16 sweep + PPL quality table + the publish checklist pass
