"""Exploratory protocol v1: write the five comparison configurations.

Derived from the official smoke run's resolved config
(v3_integration/runs/v3_smoke_fgat_v3_fedavg_final/config_used.yaml, sha256
5073bbf1...), which is read, not modified. Only the keys listed in CHANGES
differ. Refuses to overwrite.

    python -B scripts/explv1_write_configs.py
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "v3_integration/runs/v3_smoke_fgat_v3_fedavg_final/config_used.yaml"
BASE_SHA = "5073bbf151a971f5b8c6e70954abc151471c57cb78623eaa74442757e337e43b"
OUT = ROOT / "exploratory_protocol_v1/configs"
REPORT = ROOT / "exploratory_protocol_v1/allocation_report.json"

STAGES = 5
STEP_CAP = 461  # = ceil(7376/16), the longest epoch of any condition; never binds

CONDITIONS = {
    "centralized": {"training_view": "pooled", "num_clients": 1},
    "local_client_00": {"training_view": "client_00", "num_clients": 1},
    "local_client_01": {"training_view": "client_01", "num_clients": 1},
    "local_client_02": {"training_view": "client_02", "num_clients": 1},
    "fedavg": {"training_view": "all_clients", "num_clients": 3},
}


def canon(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main() -> None:
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise SystemExit("base config differs from the official smoke config")
    base = yaml.safe_load(raw)
    rep = json.loads(REPORT.read_text())
    weights = rep["class_weights"]["float64"]
    assignment = rep["assignment_sha256"]
    out = {}
    for name, c in CONDITIONS.items():
        cfg = copy.deepcopy(base)
        cfg["experiment_name"] = f"explv1_{name}"
        cfg["output_root"] = "exploratory_protocol_v1/runs"
        ds = cfg["dataset"]
        ds.pop("subset")
        ds["class_weights"] = list(weights)
        ds["selection_split"] = None
        ds["evaluate_test"] = False
        ds["population"] = "full_training_v1"
        ds["ownership"] = "source_family"
        ds["allocation_clients"] = 3
        ds["allocation_seed"] = 20261126
        ds["assignment_sha256"] = assignment
        ds["training_view"] = c["training_view"]
        cl = cfg["clients"]
        cl.pop("size_fractions")
        cl["num_clients"] = c["num_clients"]
        cl["participation_rate"] = 1.0
        cl["data_split"] = "source_family"
        fed = cfg["federated"]
        fed["rounds"] = STAGES
        fed["local_epochs"] = 1
        fed["batch_size"] = 16
        fed["learning_rate"] = 0.001
        fed["max_steps_per_round"] = STEP_CAP
        assert cfg["seed"] == 20261124 and cfg["model"]["norm"] == "groupnorm"
        assert cfg["aggregation"]["rule"] == "fedavg" and cfg["blockchain"]["backend"] == "mock"
        assert not cfg["privacy"]["dp_enabled"] and not cfg["privacy"]["secagg_enabled"]
        assert fed["init_checkpoint"] is None and fed["fedprox_mu"] == 0.0
        text = ("# exploratory_protocol_v1 comparison condition: " + name + "\n"
                "# Derived from v3_integration/runs/v3_smoke_fgat_v3_fedavg_final/config_used.yaml\n"
                "# (sha256 " + BASE_SHA + "). confirmatory_eligible=false.\n"
                "# fl_loop.run refuses dataset.population until the full-training driver exists;\n"
                "# see EXPLORATORY_PROTOCOL_V1.md.\n"
                + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False))
        p = OUT / f"{name}.yaml"
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        assert yaml.safe_load(p.read_text()) == cfg
        assert yaml.safe_load(p.read_text())["dataset"]["class_weights"] == weights
        no_name = {k: v for k, v in cfg.items() if k != "experiment_name"}
        out[name] = {"path": str(p.relative_to(ROOT)),
                     "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                     "canonical_sha256": canon(cfg),
                     "canonical_sha256_without_experiment_name": canon(no_name)}
    # the five conditions differ only where they must
    diffs = {}
    cfgs = {n: yaml.safe_load((OUT / f"{n}.yaml").read_text()) for n in CONDITIONS}

    def flat(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from flat(v, pre + k + ".")
            else:
                yield pre + k, v
    ref = dict(flat(cfgs["fedavg"]))
    for n, c in cfgs.items():
        f = dict(flat(c))
        diffs[n] = sorted(k for k in set(f) | set(ref) if f.get(k) != ref.get(k))
    record = {"base_config": str(BASE.relative_to(ROOT)), "base_config_sha256": BASE_SHA,
              "configs": out, "keys_differing_from_fedavg": diffs,
              "canonical_hash_definition": "sha256 of json.dumps(parsed YAML, sort_keys=True, "
                                           "separators=(',', ':'))"}
    p = OUT / "CONFIG_HASHES.json"
    if p.exists():
        raise SystemExit(f"refusing to overwrite {p}")
    p.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    sys.exit(main())
