#!/bin/bash
# E6 gateway-class emulation (PROTOCOL.md section 8): cgroup CPU/memory limits on the
# x86 host, not device measurements. Repository and site-packages are mounted read-only;
# only iotj_experiments/results/e6 is writable. No network, no ledger key.
# Usage: run_docker.sh RUN_DIR [REPLAY_ROUND]
set -euo pipefail
REPO=/home/sannan/VFL-SCVD-TIFS
SP=$REPO/.venv/lib/python3.12/site-packages
TS=/home/sannan/.venv/lib/python3.12/site-packages
RUN=${1:?run dir}; RR=${2:-5}
OUT=$REPO/iotj_experiments/results/e6; mkdir -p "$OUT"
for cpus in 1 2 4; do for mem in 1g 2g; do
  label="docker_cpus${cpus}_mem${mem}"
  [ -f "$OUT/$label.json" ] && { echo "exists $label"; continue; }
  docker run --rm --network none --cpus "$cpus" --memory "$mem" --memory-swap "$mem" \
    -v "$REPO":/repo:ro -v "$SP":/sp:ro \
    -v "$TS/tree_sitter":/ts/tree_sitter:ro -v "$TS/tree_sitter_solidity":/ts/tree_sitter_solidity:ro \
    -v "$OUT":/out -w /repo -e PYTHONPATH=/ts:/sp:/repo -e PYTHONDONTWRITEBYTECODE=1 \
    -e CUDA_VISIBLE_DEVICES= --user "$(id -u):$(id -g)" python:3.12-slim \
    python -W ignore scripts/iotj_edge_bench.py run --sample iotj_experiments/e6/sample.json \
      --run-dir "$RUN" --replay-round "$RR" --threads "$cpus" --label "$label" \
      --out "/out/$label.json" \
    || echo "{\"label\": \"$label\", \"failed\": true, \"exit\": $?}" > "$OUT/$label.failed.json"
done; done
