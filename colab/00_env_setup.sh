#!/bin/bash
# ============================================================
# InferenceLab · 00_env_setup.sh — run FIRST (Colab or Kaggle)
# v2: LOUD failures (no masked pip errors) + exact version pins.
# Takes ~5-8 min. If this fails, STOP — do not start the server.
# ============================================================
set -euo pipefail
echo "=== python: $(python -V) ==="
nvidia-smi | head -12 || echo "no GPU visible — STOP here"

echo "=== [1/4] vllm==0.11.0 (large download) ==="
pip install --no-cache-dir "vllm==0.11.0" 2>&1 | tail -5

echo "=== [2/4] exact transformers/tokenizers vLLM 0.11.0 needs ==="
# Colab/Kaggle preinstall transformers 5.x; vLLM 0.11.0 crashes on it:
#   AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended
# Downgrades by other packages (transformers 4.46) break it too.
pip install --no-cache-dir "transformers==4.55.2" "tokenizers>=0.21.1,<0.22" 2>&1 | tail -5

echo "=== [3/4] client + harness deps ==="
pip install --no-cache-dir "openai>=1.40" aiohttp pandas matplotlib 2>&1 | tail -3

echo "=== [4/4] version verification gate ==="
python - <<'PY'
import transformers, tokenizers, torch
assert transformers.__version__ == "4.55.2", f"FATAL: transformers {transformers.__version__} != 4.55.2"
print("transformers", transformers.__version__, "| tokenizers", tokenizers.__version__)
print("torch", torch.__version__, "| cuda", torch.version.cuda, "|", torch.cuda.get_device_name(0))
import vllm
print("vllm", vllm.__version__, "OK")
PY

pip list 2>/dev/null | grep -Ei "^(vllm|torch|transformers|tokenizers|openai) " | tee colab/versions.txt
echo "=== env ready ==="
