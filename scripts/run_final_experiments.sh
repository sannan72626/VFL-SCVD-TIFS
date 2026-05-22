#!/bin/bash
set -e
cd /home/sannan/VFL-SCVD-TIFS
PYTHON=/home/sannan/.venv/bin/python
LOG_DIR=/home/sannan/VFL-SCVD-TIFS/logs

CONFIGS=(
    "configs/config_fn_gat_10clients.yaml"
    "configs/config_fn_gat_fltrust_signflip40.yaml"
)

TOTAL=${#CONFIGS[@]}
IDX=0
for cfg in "${CONFIGS[@]}"; do
    IDX=$((IDX + 1))
    base=$(basename "$cfg" .yaml)
    logfile="$LOG_DIR/fl_${base}.log"
    echo ""
    echo "========================================"
    echo "[$IDX/$TOTAL] $cfg"
    echo "Log: $logfile"
    echo "========================================"
    $PYTHON -m src.fl_loop --config "$cfg" 2>&1 | tee "$logfile"
    echo "[$IDX/$TOTAL] DONE"
done
echo "All $TOTAL experiments complete."
