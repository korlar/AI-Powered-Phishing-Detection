#!/usr/bin/env bash
# Tokenise (CPU), wait until at least 5,500 MiB of GPU memory is free, then retrain v3.
cd "$(dirname "$0")/.."
[ -f data/tokenized_v3r/email/dataset_dict.json ] || python3 -m src.preprocess.tokenize_datasets \
  --data-dir data/processed_v3r --out-root data/tokenized_v3r --only email || exit 1
echo "[$(date '+%F %T')] tokenized; waiting for GPU memory"
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 5500 ]; do sleep 30; done
echo "[$(date '+%F %T')] GPU free"
exec bash scripts/run_v3_retrain.sh
