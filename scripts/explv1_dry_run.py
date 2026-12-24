"""Exploratory protocol v1: data-construction dry run (no training, no scoring).

For each comparison config this exercises the full-training mode's real path:
config validation, the loop's refusal, the verified manifest read, the
family-atomic allocation, graph loading with per-graph file and model-input
hash checks, client construction, model construction after the run seed, the
evidence policy, the federated state-schema check and the aggregator /
validator / mock-chain constructors. Batches are collated (shuffle=False)
only to confirm the batch count of one epoch; no model forward pass,
backward pass or optimizer step is run, and val/test/fltrust_root are never
opened (only split_report.json's aggregate readiness block is read, by
split_record_v3).

    python -B scripts/explv1_dry_run.py <scratch dir for constructor side files>

Writes (refuses to overwrite) exploratory_protocol_v1/dry_run/results.json.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import yaml  # noqa: E402

from src import fl_loop  # noqa: E402
from src import model_binding as mb  # noqa: E402
from src.aggregator import FedAvgAggregator  # noqa: E402
from src.client import FederatedClient  # noqa: E402
from src.evidence_policy import V3_EVIDENCE_POLICY, policy_for_run  # noqa: E402
from src.fgat_v3_federated import (build_v3_full_training_datasets,  # noqa: E402
                                   check_federated_state_schema, full_training_view,
                                   read_manifest_v3, source_of, split_record_v3)
from src.graph_data import make_graph_loader  # noqa: E402
from src.mock_chain import MockPureChain  # noqa: E402
from src.model import build_model_from_config  # noqa: E402
from src.model_dispatch import evidence_status as model_evidence_status  # noqa: E402
from src.modes import (FULL_TRAINING_DRIVER_MISSING, UnsupportedModeError,  # noqa: E402
                       refuse_unimplemented_full_training, validate_config)
from src.validator import Validator  # noqa: E402

PROTO = ROOT / "exploratory_protocol_v1"
CONDITIONS = ["centralized", "local_client_00", "local_client_01", "local_client_02", "fedavg"]
STAGES = 5


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(scratch: Path) -> None:
    out_path = PROTO / "dry_run/results.json"
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    if os.environ.get("PURECHAIN_PRIVATE_KEY"):
        raise SystemExit("run with PURECHAIN_PRIVATE_KEY unset")
    if scratch.exists():
        raise SystemExit(f"scratch dir {scratch} exists; give a fresh one")
    report = json.loads((PROTO / "allocation_report.json").read_text())
    frozen_parts = {}
    for k in range(3):
        doc = json.loads((PROTO / f"assignment/client_{k:02d}.json").read_text())
        frozen_parts[k] = [e["function_id"] for e in doc["entries"]]
    train_ids = Counter(e["function_id"] for e in read_manifest_v3(
        ROOT / "data/splits/fgat_v3", "train")["entries"])

    results = {"protocol": "exploratory_protocol_v1", "confirmatory_eligible": False,
               "no_training": {"forward_passes": 0, "backward_passes": 0, "optimizer_steps": 0,
                               "checkpoints_scored": 0, "val_test_records_opened": 0},
               "conditions": {}}
    init_digests = {}
    for name in CONDITIONS:
        cpath = PROTO / f"configs/{name}.yaml"
        cfg = yaml.safe_load(cpath.read_text())
        r: dict = {"config": str(cpath.relative_to(ROOT)), "config_sha256": sha_file(cpath)}

        # 1. validation and loop refusal
        caveats = validate_config(copy.deepcopy(cfg))
        r["validate_config"] = {"accepted": True, "caveats": caveats}
        try:
            refuse_unimplemented_full_training(cfg)
            r["loop_refusal"] = "NOT RAISED"
        except UnsupportedModeError as exc:
            r["loop_refusal"] = {"raised": "UnsupportedModeError", "message": str(exc)}
        out_root = ROOT / cfg["output_root"] / cfg["experiment_name"]
        try:
            fl_loop.run(copy.deepcopy(cfg))
            r["fl_loop_run"] = "NOT REFUSED"
        except UnsupportedModeError as exc:
            r["fl_loop_run"] = {"refused": "UnsupportedModeError",
                                "output_root_created": out_root.exists(),
                                "message_prefix": str(exc)[:80]}

        # 2. the loop's order up to model construction (fl_loop.run L199-L466)
        fl_loop._set_seed(cfg["seed"])
        rng0 = torch.get_rng_state().clone()
        split_rec = split_record_v3(cfg["dataset"]["split_dir"])
        ds = cfg["dataset"]
        view, vk = full_training_view(ds, ds["allocation_clients"])
        b = build_v3_full_training_datasets(
            ds["split_dir"], ds["allocation_clients"], ds["allocation_seed"], view, vk,
            expected_assignment_sha256=ds["assignment_sha256"],
            batch_size=cfg["federated"]["batch_size"],
            max_steps_per_round=cfg["federated"]["max_steps_per_round"], load_graphs=True)
        rng_unchanged = torch.equal(rng0, torch.get_rng_state())
        dsets = b["clients"]
        cw = torch.tensor(ds["class_weights"], dtype=torch.float32)
        clients = [FederatedClient(
            client_id=f"client_{i:02d}", dataset=d, local_epochs=cfg["federated"]["local_epochs"],
            batch_size=cfg["federated"]["batch_size"],
            learning_rate=cfg["federated"]["learning_rate"], device=torch.device("cpu"),
            dp_enabled=False, artifact_dir=str(scratch / name / "artifacts"), class_weights=cw,
            model_type="gat", secagg_enabled=False, num_clients=len(dsets),
            secagg_seed=cfg["seed"]) for i, d in enumerate(dsets)]
        model = build_model_from_config(cfg)
        ident = mb.initial_identity(mb.snapshot_state(model.state_dict()), None)
        init_digests[name] = ident.state_digest
        policy = policy_for_run(model, True)
        schema = check_federated_state_schema(model)
        agg = FedAvgAggregator(dishonest=False, secagg_prescaled=False, evidence_policy=policy)
        chain = MockPureChain(ledger_path=str(scratch / name / "chain_ledger.json"),
                              num_validators=cfg["blockchain"]["num_validators"],
                              quorum=cfg["blockchain"]["quorum"])
        vals = [Validator(validator_id=f"validator_{i:02d}",
                          artifact_dir=str(scratch / name / "artifacts"), krum_f=1,
                          require_metadata=True, evidence_policy=policy)
                for i in range(cfg["blockchain"]["num_validators"])]

        # 3. data checks
        frozen_view = ([frozen_parts[k] for k in range(3)] if view == "all_clients" else
                       [[f for k in range(3) for f in frozen_parts[k]]] if view == "pooled" else
                       [frozen_parts[vk]])
        views_ids = [[e["function_id"] for e in v] for v in b["views"]]
        parts_ids = Counter(e["function_id"] for p in b["parts"] for e in p)
        fam_clients: dict = {}
        for k, p in enumerate(b["parts"]):
            for e in p:
                fam_clients.setdefault(e["family_id"], set()).add(k)
        bs = cfg["federated"]["batch_size"]
        batch_counts = []
        for d in dsets:
            sizes = [int(bt.num_graphs) for bt in make_graph_loader(d, batch_size=bs, shuffle=False)]
            batch_counts.append({"batches": len(sizes), "examples": sum(sizes),
                                 "last_batch": sizes[-1],
                                 "expected_batches": math.ceil(len(d) / bs)})
        r["data"] = {
            "training_view": b["info"]["training_view"],
            "manifests_opened": b["info"]["manifests_opened"],
            "selection_set": b["selection"], "test_set": b["test"],
            "selection_split": b["info"]["selection_split"],
            "test_loaded": b["info"]["test_loaded"],
            "split_record_manifests_not_opened": sorted(split_rec["manifests_not_opened"]),
            "assignment_sha256": b["allocation"]["assignment_sha256"],
            "assignment_matches_config": b["allocation"]["assignment_sha256"] == ds["assignment_sha256"],
            "allocation_partition_equals_7376_train_multiset": parts_ids == train_ids,
            "families_split": sorted(f for f, ks in fam_clients.items() if len(ks) > 1),
            "allocation_clients_nonempty": all(b["parts"]),
            "views_equal_frozen_assignment_manifests": [sorted(a) == sorted(f) for a, f in
                                                        zip(views_ids, frozen_view)],
            "view_rows": [len(v) for v in b["views"]],
            "view_class_counts": [dict(sorted(Counter(e["label"] for e in v).items()))
                                  for v in b["views"]],
            "view_source_counts": [dict(sorted(Counter(source_of(e["function_id"]) for e in v).items()))
                                   for v in b["views"]],
            "graphs_loaded_and_hash_verified": sum(len(d) for d in dsets),
            "graph_ids_unique_within_view": all(len(set(v)) == len(v) for v in views_ids),
            "hidden_selection_subset_rows": sum(train_ids.values()) - sum(parts_ids.values()),
            "per_epoch_batches": batch_counts,
            "max_steps_per_round": cfg["federated"]["max_steps_per_round"],
            "cap_covers_epoch": all(cfg["federated"]["max_steps_per_round"] >= c["batches"]
                                    for c in batch_counts),
            "row_visits_over_schedule": STAGES * sum(len(d) for d in dsets),
            "optimizer_steps_expected_not_matched": STAGES * sum(c["batches"] for c in batch_counts),
        }
        r["model"] = {
            "architecture": type(model).__name__,
            "identity_sha256": model.identity()["identity_sha256"],
            "norm": cfg["model"]["norm"],
            "state_schema_sha256": schema.get("state_schema_sha256"),
            "num_tensors": schema.get("num_tensors"),
            "num_parameters": schema.get("num_parameters"),
            "evidence_status": model_evidence_status(model),
            "evidence_policy": policy.name, "policy_is_v3": policy is V3_EVIDENCE_POLICY,
            "initial_state_digest": ident.state_digest,
            "initial_raw_state_sha256": ident.raw_state_sha256,
            "torch_rng_unchanged_by_data_build": rng_unchanged,
        }
        r["interfaces"] = {
            "clients_constructed": len(clients),
            "client_num_samples": [len(c.dataset) for c in clients],
            "client_max_steps_per_round_attr": "set by fl_loop.run after construction",
            "class_weights_float32": cw.tolist(),
            "fedavg_aggregator": type(agg).__name__, "mock_chain": type(chain).__name__,
            "validators": len(vals),
        }
        results["conditions"][name] = r

    # cross-condition checks
    c = results["conditions"]
    alloc = report["clients"]
    results["cross_condition"] = {
        "common_initial_state_digest": len(set(init_digests.values())) == 1,
        "initial_state_digest": sorted(set(init_digests.values())),
        "row_visits": {n: c[n]["data"]["row_visits_over_schedule"] for n in CONDITIONS},
        "local_only_collective_row_visits": sum(c[n]["data"]["row_visits_over_schedule"]
                                                for n in CONDITIONS if n.startswith("local")),
        "fedavg_client_rows_equal_allocation_report": c["fedavg"]["data"]["view_rows"] ==
        [a["rows"] for a in alloc],
        "local_rows_equal_allocation_report": [c[f"local_client_{k:02d}"]["data"]["view_rows"][0]
                                               for k in range(3)] == [a["rows"] for a in alloc],
        "same_class_weights_everywhere": len({tuple(yaml.safe_load(
            (PROTO / f"configs/{n}.yaml").read_text())["dataset"]["class_weights"])
            for n in CONDITIONS}) == 1,
    }
    results["missing_driver_support"] = list(FULL_TRAINING_DRIVER_MISSING)
    x = results["cross_condition"]
    ok = (x["common_initial_state_digest"] and x["local_only_collective_row_visits"] == 36880
          and x["row_visits"]["centralized"] == 36880 and x["row_visits"]["fedavg"] == 36880
          and x["fedavg_client_rows_equal_allocation_report"] and x["local_rows_equal_allocation_report"]
          and x["same_class_weights_everywhere"]
          and all(isinstance(r["loop_refusal"], dict) and isinstance(r["fl_loop_run"], dict)
                  and not r["fl_loop_run"]["output_root_created"]
                  and r["data"]["assignment_matches_config"]
                  and r["data"]["allocation_partition_equals_7376_train_multiset"]
                  and not r["data"]["families_split"] and r["data"]["allocation_clients_nonempty"]
                  and all(r["data"]["views_equal_frozen_assignment_manifests"])
                  and r["data"]["selection_set"] is None and r["data"]["test_set"] is None
                  and r["data"]["manifests_opened"] == ["train", "client_train"]
                  and r["data"]["hidden_selection_subset_rows"] == 0
                  and r["data"]["cap_covers_epoch"]
                  and all(bc["batches"] == bc["expected_batches"] for bc in r["data"]["per_epoch_batches"])
                  and r["model"]["torch_rng_unchanged_by_data_build"]
                  and r["model"]["policy_is_v3"]
                  for r in c.values()))
    results["all_checks_passed"] = bool(ok)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1, default=str) + "\n")
    print(json.dumps({"all_checks_passed": ok, "results_sha256": sha_file(out_path),
                      **results["cross_condition"]}, indent=1))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
