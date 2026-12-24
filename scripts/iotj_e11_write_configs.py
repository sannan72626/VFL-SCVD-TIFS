"""Write the E11 poisoning / Multi-Krum configs (iotj_experiments/e11/PROTOCOL_E11.md).

Each config is the E1 fedavg config of the same fold at seed 20261124
(iotj_experiments/configs/cv/fold{k}/s20261124/fedavg.yaml), changed only in:
  experiment_name, output_root, clients.num_clients = dataset.allocation_clients = 6,
  dataset.assignment_sha256 (recomputed for 6 clients, same allocation seed),
  aggregation.rule / aggregation.f, and the attack block.
Malicious client: client_00 (fl_loop selects client_00 .. client_{k-1}; k = round(6 * 1/6) = 1).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.fgat_v3_federated import family_source_stratified_allocation, read_manifest_v3  # noqa

SEED = 20261124
N_CLIENTS = 6
RULES = ["fedavg", "krum"]
ATTACKS = ["none", "sign_flip", "noise", "label_flip"]
OUT = ROOT / "iotj_experiments" / "configs" / "e11"


def main() -> int:
    index = {}
    for k in range(5):
        base = yaml.safe_load((ROOT / f"iotj_experiments/configs/cv/fold{k}/s{SEED}/fedavg.yaml").read_text())
        pool = read_manifest_v3(ROOT / base["dataset"]["split_dir"], "client_train")["entries"]
        client_of_row, alloc = family_source_stratified_allocation(
            pool, N_CLIENTS, base["dataset"]["allocation_seed"])
        sizes = [client_of_row.count(c) for c in range(N_CLIENTS)]
        index[f"fold{k}"] = {"assignment_sha256": alloc["assignment_sha256"], "client_rows": sizes,
                             "client_00_class_counts": [sum(1 for e, c in zip(pool, client_of_row)
                                                            if c == 0 and e["label"] == y)
                                                        for y in range(4)]}
        for rule in RULES:
            for atk in ATTACKS:
                cfg = copy.deepcopy(base)
                cfg["experiment_name"] = f"iotj_e11_f{k}_{rule}_{atk}"
                cfg["output_root"] = "iotj_experiments/runs/e11"
                cfg["clients"]["num_clients"] = N_CLIENTS
                cfg["dataset"]["allocation_clients"] = N_CLIENTS
                cfg["dataset"]["assignment_sha256"] = alloc["assignment_sha256"]
                cfg["aggregation"] = {"rule": rule, "f": 1}
                cfg["attack"].update(client_attack_enabled=(atk != "none"),
                                     malicious_ratio=(1 / N_CLIENTS if atk != "none" else 0.0),
                                     attack_type=(atk if atk != "none" else "sign_flip"),
                                     aggregator_dishonest=False, dishonest_evidence=False)
                path = OUT / f"fold{k}" / f"{rule}_{atk}.yaml"
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    raise FileExistsError(path)
                path.write_text(f"# IoT-J E11 (exploratory): {rule}, attack {atk}, fold {k}, seed {SEED}, "
                                f"{N_CLIENTS} clients\n" + yaml.safe_dump(cfg, sort_keys=False))
                assert yaml.safe_load(path.read_text()) == cfg
    (OUT / "e11_index.json").write_text(json.dumps(index, indent=1))
    print(json.dumps(index, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
