"""E11 driver (exploratory): client poisoning and Multi-Krum on FunctionGATv3.

src/modes._validate_v3 accepts FunctionGATv3 only with FedAvg and no attacks, because
that is the integrated, verified combination. E11 deliberately runs outside it. This
driver replaces fl_loop.validate_config for the run only:
  1. The E11-specific fields are checked here (rule in {fedavg, krum}, f = 1,
     n >= 2f + 3, attack in {none, sign_flip, noise, label_flip} with exactly one
     malicious client, no dishonest aggregator or evidence, mock backend).
  2. The original validate_config is called on a copy of the config with
     aggregation.rule = fedavg and the client attack disabled, so every other v3 and
     full_training_v1 check still applies unchanged.
  3. An E11 caveat is appended to the returned caveats (recorded in run_provenance).
Everything else is iotj_run_fl.py: the seed's initial identity replaces the pin, then
the unmodified fl_loop.run executes (training, commitments, aggregation, 4 validators
replaying the aggregation, quorum 3, installation, final checkpoint). No src file is
changed.

Usage: python scripts/iotj_e11_run.py --config <yaml> [--threads N]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

import iotj_run_fl as base  # noqa: E402
from src import fl_loop  # noqa: E402
from src.modes import UnsupportedModeError  # noqa: E402

E11_ATTACKS = {"sign_flip", "noise", "label_flip"}
E11_CAVEAT = ("E11 exploratory: FunctionGATv3 run outside the integrated combination "
              "(aggregation rule and/or client attack relaxed by scripts/iotj_e11_run.py; "
              "all other v3/full_training_v1 checks applied). Not confirmatory.")

_orig_validate = fl_loop.validate_config


def e11_validate(cfg: dict) -> list[str]:
    def no(msg: str) -> None:
        raise UnsupportedModeError(f"E11: {msg}")
    agg = cfg.get("aggregation", {})
    atk = cfg.get("attack", {})
    n = cfg["clients"]["num_clients"]
    if agg.get("rule") not in ("fedavg", "krum"):
        no(f"aggregation.rule={agg.get('rule')!r}")
    if agg.get("f") != 1:
        no(f"aggregation.f={agg.get('f')!r}; E11 uses f = 1")
    if agg.get("rule") == "krum" and n < 2 * agg["f"] + 3:
        no(f"Multi-Krum needs n >= 2f+3, got n={n}")
    if atk.get("aggregator_dishonest") or atk.get("dishonest_evidence"):
        no("aggregator-side attacks are not part of E11")
    if atk.get("client_attack_enabled"):
        if atk.get("attack_type") not in E11_ATTACKS:
            no(f"attack_type={atk.get('attack_type')!r}")
        if int(round(n * atk.get("malicious_ratio", 0.0))) != 1:
            no("E11 uses exactly one malicious client")
    if cfg.get("blockchain", {}).get("backend") != "mock":
        no("E11 uses the mock ledger")
    shadow = copy.deepcopy(cfg)
    shadow["aggregation"]["rule"] = "fedavg"
    shadow["attack"]["client_attack_enabled"] = False
    return list(_orig_validate(shadow)) + [E11_CAVEAT]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    cfg = fl_loop._load_config(a.config)
    init = base.expected_initial_state(cfg)
    print(json.dumps({"seed": cfg["seed"], "expected_initial_state": init,
                      "rule": cfg["aggregation"]["rule"],
                      "attack": (cfg["attack"]["attack_type"] if cfg["attack"]["client_attack_enabled"]
                                 else "none")}), flush=True)
    fl_loop.FULL_TRAINING_V1_INITIAL_STATE = init
    fl_loop.validate_config = e11_validate
    fl_loop.run(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
