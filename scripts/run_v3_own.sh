#!/usr/bin/env bash
# Private own-email model: tokenize, then train, all inside private_email/. Re-run to resume.
# The log holds progress and scores only, never email text.
#   nohup bash scripts/run_v3_own.sh >> logs/v3_own.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export WANDB_MODE=disabled HF_HUB_OFFLINE=1   # nothing is sent online
stamp() { echo "[$(date '+%F %T')] $*"; }

if [ ! -f private_email/data_v3o/email_train.csv ]; then
  stamp "private_email/data_v3o missing: run python3 -m src.preprocess.build_v3_own first"; exit 1
fi

if [ ! -f private_email/tokenized_v3o/email/dataset_dict.json ]; then
  stamp "tokenizing email"
  python3 -m src.preprocess.tokenize_datasets --data-dir private_email/data_v3o --out-root private_email/tokenized_v3o --only email
else stamp "already tokenized, skipping"; fi

out="private_email/models/email-roberta-v3-own"
if [ -f "$out/model.safetensors" ] && [ -f "$out/train_metrics.json" ]; then
  stamp "model already trained, skipping"
else
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "${free:-0}" -lt 5500 ]; then stamp "only ${free} MiB GPU memory free (need 5500): close other GPU programs and run again"; exit 1; fi
  resume=""
  if compgen -G "$out/checkpoint-*" > /dev/null; then resume="--resume"; fi
  stamp "training ${resume:-from scratch}"
  python3 -m src.models.train_roberta --task email --config configs/training_v3_own.yaml $resume
  stamp "training finished"
fi
stamp "ALL STAGES COMPLETE"
