#!/bin/bash
# runs one E3/E4-graph job: variant fold seed (claims an atomic lock so two workers never duplicate)
cd /home/sannan/VFL-SCVD-TIFS
set -- $1
mkdir iotj_experiments/logs/e3_locks/$1_$2_$3 2>/dev/null || exit 0
CUDA_VISIBLE_DEVICES="" PYTHONPATH=/tmp/claude-1000/s/754440038569/scratchpad/ts_overlay:. env -u PURECHAIN_PRIVATE_KEY \
  .venv/bin/python -B -W ignore scripts/iotj_train_central.py --variant $1 --fold $2 --seed $3 --threads 2 \
  >> iotj_experiments/logs/e3_runs.jsonl 2>> iotj_experiments/logs/e3_errors.txt
