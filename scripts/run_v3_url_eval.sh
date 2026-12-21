#!/usr/bin/env bash
# Waits for models/url-roberta-v3 to finish training, then runs both v3 URL evaluations.
#   nohup bash scripts/run_v3_url_eval.sh >> logs/v3_url_eval.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
stamp() { echo "[$(date '+%F %T')] $*"; }
if [ "$(pgrep -fc 'run_v3_url_eval.sh')" -gt 1 ]; then stamp "evaluation waiter already running; exiting"; exit 0; fi
until [ -f models/url-roberta-v3/train_metrics.json ]; do sleep 600; done
stamp "v3 URL model trained; evaluating test splits"
python3 scripts/evaluate_v3_url.py --device cuda
stamp "real-email links with v3"
python3 scripts/url_real_email_check.py --model v3 --device cuda
stamp "EVALUATION COMPLETE"
