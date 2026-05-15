#!/usr/bin/env bash
# Run all four headline experiments back-to-back.
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/run_baseline.sh
bash scripts/run_dp.sh
bash scripts/run_verify_attack.sh

# Non-IID variant of the baseline.
python -m src.fl_loop \
  --config configs/config.yaml \
  --experiment-name baseline_non_iid \
  --split non_iid \
  --dp-enabled false \
  --client-attack-enabled false \
  --aggregator-dishonest false

echo
echo "All experiments complete. See outputs/<experiment>/results/final_metrics.json."
