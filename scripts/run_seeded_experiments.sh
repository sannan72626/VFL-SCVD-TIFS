#!/bin/bash
# Runs all seeded experiments sequentially (PureChain requires sequential nonces).
# Seeds: 123 and 7 for IID, non-IID, DP-sigma0.5; then signflip40.

set -e
cd /home/sannan/VFL-SCVD-TIFS
PYTHON=/home/sannan/.venv/bin/python
LOG_DIR=/home/sannan/VFL-SCVD-TIFS/logs

CONFIGS=(
    "configs/config_fn_gat_iid_s123.yaml"
    "configs/config_fn_gat_iid_s7.yaml"
    "configs/config_fn_gat_noniid_s123.yaml"
    "configs/config_fn_gat_noniid_s7.yaml"
    "configs/config_fn_gat_dp_s05_s123.yaml"
    "configs/config_fn_gat_dp_s05_s7.yaml"
    "configs/config_fn_gat_signflip40.yaml"
)

TOTAL=${#CONFIGS[@]}
IDX=0

for cfg in "${CONFIGS[@]}"; do
    IDX=$((IDX + 1))
    # Extract experiment name from config filename
    base=$(basename "$cfg" .yaml)
    logfile="$LOG_DIR/fl_${base}.log"
    echo ""
    echo "========================================"
    echo "[$IDX/$TOTAL] Running: $cfg"
    echo "Log: $logfile"
    echo "========================================"
    $PYTHON -m src.fl_loop --config "$cfg" 2>&1 | tee "$logfile"
    echo "[$IDX/$TOTAL] DONE: $cfg"
done

echo ""
echo "All $TOTAL experiments complete."
