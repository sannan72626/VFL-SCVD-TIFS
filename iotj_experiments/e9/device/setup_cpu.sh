#!/usr/bin/env bash
# E9 arm A (CPU), for the Raspberry Pi and the Jetson. See PROTOCOL_E9.md section 4.
# Creates .venv-e9 in the bundle root with Python 3.12 and the package versions used in
# E6. Needs internet access once. Run from the bundle root:  bash iotj_experiments/e9/device/setup_cpu.sh
set -euo pipefail
cd "$(dirname "$0")/../../.." && [ -f scripts/iotj_edge_bench.py ] || { echo "cannot find the bundle root"; exit 1; }

if ! command -v uv >/dev/null 2>&1; then
  cat <<'MSG'
uv is not installed. It provides Python 3.12 on any OS (Raspberry Pi OS ships 3.11 or 3.13,
JetPack 6 ships 3.10). Install it, open a new shell, and rerun this script:
    curl -LsSf https://astral.sh/uv/install.sh | sh
MSG
  exit 1
fi
# tree-sitter-solidity may build from source on aarch64 if no wheel matches.
command -v cc >/dev/null 2>&1 || echo "WARNING: no C compiler found; if the install fails, run: sudo apt install build-essential"

uv python install 3.12
uv venv --python 3.12 .venv-e9
# On aarch64, torch from PyPI is the CPU-only build.
uv pip install --python .venv-e9/bin/python -r iotj_experiments/e9/device/requirements-cpu.txt

.venv-e9/bin/python - <<'PY'
import platform, torch, torch_geometric, numpy, yaml, tree_sitter, tree_sitter_solidity
from importlib.metadata import version
print("python", platform.python_version(), platform.machine())
for p in ("torch", "torch_geometric", "numpy", "PyYAML", "tree-sitter", "tree-sitter-solidity"):
    print(p, version(p))
print("cuda available:", torch.cuda.is_available())
assert torch.__version__.startswith("2.7.1"), "torch version differs from E6 (2.7.1); record it as a deviation"
PY
echo "setup_cpu.sh: OK"
