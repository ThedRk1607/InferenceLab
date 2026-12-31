#!/bin/bash
# ============================================================
# Push InferenceLab notebook to Kaggle as a live kernel.
# Usage: bash push_to_kaggle.sh
# Requires: kaggle_push/kaggle.json (API token from kaggle.com/settings)
# ============================================================
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ ! -f "$DIR/kaggle.json" ]; then
  echo "ERROR: $DIR/kaggle.json not found."
  echo "Get it: kaggle.com -> Settings -> API -> Create New Token (downloads kaggle.json),"
  echo "then:   cp ~/Downloads/kaggle.json \"$DIR/\""
  exit 1
fi
# extract username from the token
USER=$("$DIR/../../.deps/bin/python" -c "import json;print(json.load(open('$DIR/kaggle.json'))['username'])" 2>/dev/null \
  || "/Users/deepakkumar/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/bin/python3" -c "import json;print(json.load(open('$DIR/kaggle.json'))['username'])")
echo "kaggle user: $USER"
# fill in the kernel id
sed -i '' "s|YOUR_KAGGLE_USERNAME/$|${USER}/|" "$DIR/kernel-metadata.json"
PYTHONPATH="$DIR/../.deps" KAGGLE_CONFIG_DIR="$DIR" \
  "/Users/deepakkumar/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/bin/python3" -m kaggle kernels push -p "$DIR"
echo ""
echo "=== Live at: https://www.kaggle.com/code/${USER}/inferencelab-48h-sprint ==="
echo "Next: open it -> Settings (right panel) -> Accelerator: GPU T4 x2 -> Save & Run All (Commit)"
