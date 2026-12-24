#!/bin/bash
cd /home/sannan/VFL-SCVD-TIFS
while read k s v; do
  PYTHONPATH=/home/sannan/.venvs/iotj_extra:. env -u PURECHAIN_PRIVATE_KEY OMP_NUM_THREADS=2 .venv/bin/python -B -W ignore scripts/iotj_codebert.py --fold $k --seed $s --view $v >> iotj_experiments/logs/codebert_runs.jsonl 2>> iotj_experiments/logs/codebert_errors.txt
done < iotj_experiments/logs/queue_codebert.txt
echo codebert done
