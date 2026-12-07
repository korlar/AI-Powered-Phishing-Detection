#!/usr/bin/env bash
# Resumable v3 email pipeline: tokenization -> email training (class-weighted). URL model stays v2.
# Prerequisites: python3 -m src.preprocess.build_v3_email && python3 -m src.preprocess.split_v3_email
# Safe to re-run after an interruption: finished stages are skipped, training resumes from its checkpoint.
#   nohup bash scripts/run_v3_pipeline.sh >> logs/v3_pipeline.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
stamp() { echo "[$(date '+%F %T')] $*"; }

if [ ! -f data/processed_v3/email_train.csv ]; then
  stamp "v3 splits missing: run build_v3_email and split_v3_email first"; exit 1
fi

if [ ! -f data/tokenized_v3/email/dataset_dict.json ]; then
  stamp "stage 1: tokenizing email"
  python3 -m src.preprocess.tokenize_datasets --data-dir data/processed_v3 --out-root data/tokenized_v3 --only email
else stamp "stage 1: email already tokenized, skipping"; fi

out="models/email-roberta-v3"
if [ -f "$out/model.safetensors" ] && [ -f "$out/train_metrics.json" ]; then
  stamp "stage 2: email model already trained, skipping"
else
  resume=""
  if compgen -G "$out/checkpoint-*" > /dev/null; then resume="--resume"; fi
  stamp "stage 2: training email ${resume:-from scratch}"
  python3 -m src.models.train_roberta --task email --config configs/training_v3.yaml $resume
  stamp "stage 2: email training finished"
fi
stamp "ALL STAGES COMPLETE"
