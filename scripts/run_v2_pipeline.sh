#!/usr/bin/env bash
# Resumable v2 pipeline: corrected corpora -> tokenization -> URL training -> email training.
# Safe to re-run after any interruption: finished stages are skipped and an interrupted
# training run resumes from its latest checkpoint.
#   nohup bash scripts/run_v2_pipeline.sh >> logs/v2_pipeline.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
stamp() { echo "[$(date '+%F %T')] $*"; }

if [ ! -f data/processed_v2/provenance.json ]; then
  stamp "stage 1: building v2 corpora"; python3 -m src.preprocess.build_v2_corpora
else stamp "stage 1: v2 corpora exist, skipping"; fi

for task in url email; do
  if [ ! -f "data/tokenized_v2/$task/dataset_dict.json" ]; then
    stamp "stage 2: tokenizing $task"
    python3 -m src.preprocess.tokenize_datasets --data-dir data/processed_v2 --out-root data/tokenized_v2 --only "$task"
  else stamp "stage 2: $task already tokenized, skipping"; fi
done

for task in url email; do
  out="models/${task}-roberta-v2"
  if [ -f "$out/model.safetensors" ] && [ -f "$out/train_metrics.json" ]; then
    stamp "stage 3: $task model already trained, skipping"; continue
  fi
  resume=""
  if compgen -G "$out/checkpoint-*" > /dev/null; then resume="--resume"; fi
  stamp "stage 3: training $task ${resume:-from scratch}"
  python3 -m src.models.train_roberta --task "$task" --config configs/training_v2.yaml $resume
  stamp "stage 3: $task training finished"
done
stamp "ALL STAGES COMPLETE"
