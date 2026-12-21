#!/usr/bin/env bash
# Resumable v3 URL pipeline: tokenize -> train. Start ONLY after the author approves training.
#   nohup bash scripts/run_v3_url_pipeline.sh >> logs/v3_url_pipeline.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
stamp() { echo "[$(date '+%F %T')] $*"; }
export WANDB_DISABLED=true WANDB_MODE=disabled

# Data is built by hand, phase by phase, with the author's approval (clean -> balance -> distribution):
#   python3 -m src.preprocess.build_v3_url --stage clean   /   --stage balance
if [ ! -f data/processed_v3_url/url_train.csv ]; then stamp "no approved v3 URL splits; stopping"; exit 1; fi

if [ ! -f data/tokenized_v3_url/url/dataset_dict.json ]; then
  stamp "stage 2: tokenizing url"
  python3 -m src.preprocess.tokenize_datasets --data-dir data/processed_v3_url --out-root data/tokenized_v3_url --only url
else stamp "stage 2: url already tokenized, skipping"; fi

out=models/url-roberta-v3
if pgrep -f "train_roberta --task url --config configs/training_v3_url.yaml" > /dev/null; then
  stamp "v3 URL training is already running; not starting a second copy"; exit 0; fi
if [ -f "$out/model.safetensors" ] && [ -f "$out/train_metrics.json" ]; then
  stamp "stage 3: already trained"; exit 0; fi
# Do not compete with another training job (e.g. the author's email run): wait for 6 GB free.
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$free" -ge 6000 ] && ! pgrep -f "train_roberta --task email" > /dev/null; then break; fi
  stamp "waiting for GPU (free ${free} MiB)"; sleep 600
done
resume=""
if compgen -G "$out/checkpoint-*" > /dev/null; then resume="--resume"; fi
stamp "stage 3: training url ${resume:-from scratch}"
python3 -m src.models.train_roberta --task url --config configs/training_v3_url.yaml $resume
stamp "ALL STAGES COMPLETE"
