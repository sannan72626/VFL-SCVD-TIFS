#!/usr/bin/env bash
# Honest clients but a dishonest aggregator that posts a corrupted global hash.
# The validator committee should detect every round's mismatch and reject.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.fl_loop \
  --config configs/config.yaml \
  --experiment-name dishonest_aggregator \
  --split iid \
  --dp-enabled false \
  --client-attack-enabled false \
  --aggregator-dishonest true
