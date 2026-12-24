#!/usr/bin/env bash
# E9 arm B (Jetson GPU, exploratory). See PROTOCOL_E9.md section 4.
# Creates .venv-e9-gpu with the system Python 3.10 of JetPack 6 and a CUDA build of torch
# from the Jetson AI Lab index (NVIDIA's own index stops at JetPack 6.1).
# Run from the bundle root:  bash iotj_experiments/e9/device/setup_jetson_gpu.sh
set -euo pipefail
cd "$(dirname "$0")/../../.." && [ -f scripts/iotj_edge_bench.py ] || { echo "cannot find the bundle root"; exit 1; }

# Index host and torch version: check https://pypi.jetson-ai-lab.io/jp6/cu126 first.
# Forum reports (2025-2026) name torch 2.8.0 for JetPack 6.2 / CUDA 12.6; some posts use
# the .dev host instead of .io. Override with E9_JETSON_INDEX / E9_JETSON_TORCH.
INDEX="${E9_JETSON_INDEX:-https://pypi.jetson-ai-lab.io/jp6/cu126}"
TORCH="${E9_JETSON_TORCH:-2.8.0}"

python3 --version
python3 -m venv .venv-e9-gpu
.venv-e9-gpu/bin/python -m pip install --upgrade pip
.venv-e9-gpu/bin/python -m pip install "torch==${TORCH}" --index-url "$INDEX"
.venv-e9-gpu/bin/python -m pip install torch_geometric==2.6.1 numpy==2.2.6 PyYAML==6.0.2 \
    tree-sitter==0.25.2 tree-sitter-solidity==1.2.13

.venv-e9-gpu/bin/python - <<'PY'
import platform, torch
from importlib.metadata import version
print("python", platform.python_version(), platform.machine())
for p in ("torch", "torch_geometric", "numpy", "PyYAML", "tree-sitter", "tree-sitter-solidity"):
    print(p, version(p))
ok = torch.cuda.is_available()
print("cuda available:", ok, torch.cuda.get_device_name(0) if ok else "")
assert ok, "CUDA is not available in this torch build; arm B cannot run (record as a deviation)"
x = torch.ones(4, device="cuda") * 2   # catches 'no kernel image is available' errors
print("cuda kernel test:", x.sum().item())
PY
echo "setup_jetson_gpu.sh: OK"
