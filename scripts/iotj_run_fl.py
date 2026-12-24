"""IoT-J revision driver for src.fl_loop full_training_v1 runs on new seeds / CV folds.

src/fl_loop.py pins the common initialisation of exploratory_protocol_v1
(FULL_TRAINING_V1_INITIAL_STATE, seed 20261124). For another seed the initial model is
different by construction, so this driver recomputes the expected initial identity for
the config's seed (same _set_seed + build_model_from_config path as fl_loop.run) and
replaces the pin at runtime before calling the unmodified fl_loop.run. No src file is
changed. Everything else (assignment hash, class weights = N/(K*N_c), complete-epoch
checks, validators, quorum, installation, checkpoint reload) is enforced by fl_loop.

Usage: python scripts/iotj_run_fl.py --config <yaml> [--threads N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src import fl_loop  # noqa: E402
from src import model_binding as mb  # noqa: E402


def expected_initial_state(cfg: dict) -> dict:
    fl_loop._set_seed(cfg["seed"])
    model = fl_loop.build_model_from_config(cfg)
    ident = mb.initial_identity(mb.snapshot_state(model.state_dict()), None)
    return {"state_digest": ident.state_digest, "raw_state_sha256": ident.raw_state_sha256}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--init-only", action="store_true")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    cfg = fl_loop._load_config(a.config)
    init = expected_initial_state(cfg)
    print(json.dumps({"seed": cfg["seed"], "expected_initial_state": init,
                      "equals_explv1_pin": init == fl_loop.FULL_TRAINING_V1_INITIAL_STATE}))
    if a.init_only:
        return 0
    fl_loop.FULL_TRAINING_V1_INITIAL_STATE = init
    fl_loop.run(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
