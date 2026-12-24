#!/usr/bin/env bash
# E10 validator environment. See iotj_experiments/e10/PROTOCOL_E10.md.
# Creates .venv-e10 in the bundle root with uv's Python 3.12. Run from the bundle root:
#   bash iotj_experiments/e10/device/setup_e10.sh
set -euo pipefail
cd "$(dirname "$0")/../../.." && [ -f scripts/iotj_validators_net.py ] || { echo "cannot find the bundle root"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || { echo "uv is not installed (see the E9 setup)"; exit 1; }
[ -e .venv-e10 ] && { echo ".venv-e10 exists; not overwriting"; exit 1; }
uv python install 3.12
uv venv --python 3.12 .venv-e10
uv pip install --python .venv-e10/bin/python -r iotj_experiments/e10/device/requirements-e10.txt
.venv-e10/bin/python - <<'PY'
import platform, torch, torch_geometric, numpy, cryptography
print("python", platform.python_version(), platform.machine(), "torch", torch.__version__,
      "pyg", torch_geometric.__version__, "numpy", numpy.__version__, "cryptography", cryptography.__version__)
assert torch.__version__.startswith("2.7.1"), "torch differs from 2.7.1; record it as a deviation"
x = torch.arange(4, dtype=torch.float32).numpy()   # the hash path uses tensor.numpy()
import src.validator, src.mock_chain, src.evidence_policy  # noqa: F401
print("imports OK")
PY
echo "setup_e10.sh: OK"
