#!/bin/bash
# ============================================================
# InferenceLab · 00_env_setup.sh — run FIRST in a Colab cell
# Installs pinned stack. Takes ~5-8 min on Colab T4.
# ============================================================
set -e
pip install -q "vllm==0.11.0" 2>&1 | tail -1
pip install -q "openai>=1.40" aiohttp pandas matplotlib fastapi uvicorn httpx pytest ruff 2>&1 | tail -1
# Colab's preinstalled packages pin transformers<4.47, which breaks vLLM 0.11.0
# (AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended).
# Force the versions vLLM actually requires, after the second pip install.
pip install -q "transformers==4.55.2" "tokenizers>=0.21.1" 2>&1 | tail -1
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0), '|', round(torch.cuda.get_device_properties(0).total_memory/1e9,1), 'GB')"
pip list 2>/dev/null | grep -Ei "^(vllm|torch|transformers|openai|guidellm|lm.eval) " | tee colab/versions.txt
nvidia-smi | head -12
echo "=== env ready ==="
