"""Manifest data path with the real FunctionGAT, FedAvg and validators.

Skipped when torch_geometric or the fixed split manifests are absent.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
import yaml

pytest.importorskip("torch_geometric")

from src import provenance as prov  # noqa: E402
from src.splits import ROOT, load_split  # noqa: E402

SPLIT_DIR = ROOT / "data" / "splits" / "fgat_v1"
SMOKE_CFG = ROOT / "phase2a" / "configs" / "smoke_fgat_fedavg.yaml"
pytestmark = pytest.mark.skipif(not SPLIT_DIR.is_dir(), reason="data/splits/fgat_v1 not built")


def _small_cfg(tmp_path: Path) -> dict:
    with open(SMOKE_CFG) as f:
        cfg = yaml.safe_load(f)
    cfg["output_root"] = str(tmp_path)
    cfg["experiment_name"] = "pipeline_test"
    cfg["dataset"]["subset"].update(max_train_graphs=40, max_holdout_graphs=20)
    cfg["clients"]["size_fractions"] = [21, 13, 6]
    cfg["federated"].update(rounds=1, batch_size=4)
    cfg["model"].update(hidden_dim=32, num_heads=4)
    return cfg


def test_manifest_dataset_rejects_modified_graph_content():
    from src.graph_data import ManifestGraphDataset
    entries = load_split(SPLIT_DIR, "client_train")[:3]
    ManifestGraphDataset(entries)
    bad = [dict(entries[0], content_sha256="0" * 64)] + entries[1:]
    with pytest.raises(ValueError, match="content does not match"):
        ManifestGraphDataset(bad)


def test_manifest_dataset_overrides_stored_label():
    from src.graph_data import ManifestGraphDataset
    e = load_split(SPLIT_DIR, "client_train")[0]
    ds = ManifestGraphDataset([dict(e, label=(e["label"] + 1) % 4)])
    assert int(ds[0].y) == (e["label"] + 1) % 4


def test_smoke_partition_is_unequal_and_never_loads_eval_splits():
    from src.graph_data import build_manifest_federated_datasets
    out = build_manifest_federated_datasets(
        SPLIT_DIR, num_clients=3, partition_seed=3, size_fractions=[21, 13, 6],
        subset={"seed": 7, "max_train_graphs": 40, "holdout_families": 2,
                "max_holdout_graphs": 20})
    assert [len(c) for c in out["clients"]] == [21, 13, 6]
    assert out["test"] is None and out["info"]["test_loaded"] is False
    allowed = {e["graph_id"] for e in load_split(SPLIT_DIR, "client_train")}
    ids = set(out["training_graph_ids"]) | set(out["selection"].graph_ids)
    assert ids <= allowed
    train_c = {e["content_sha256"] for c in out["clients"] for e in c.entries}
    assert not train_c & {e["content_sha256"] for e in out["selection"].entries}


def test_size_fractions_must_match_clients():
    from src.graph_data import build_manifest_federated_datasets
    with pytest.raises(ValueError, match="one entry per client"):
        build_manifest_federated_datasets(
            SPLIT_DIR, num_clients=2, size_fractions=[1, 1, 1],
            subset={"seed": 7, "max_train_graphs": 10, "holdout_families": 1})


def test_single_graph_final_batch_does_not_crash_functiongat(tmp_path):
    from src.client import FederatedClient
    from src.gat_model import FunctionGAT
    from src.graph_data import ManifestGraphDataset
    ds = ManifestGraphDataset(load_split(SPLIT_DIR, "client_train")[:5])
    model = FunctionGAT(node_feature_dim=41, hidden_dim=16, num_heads=2)
    client = FederatedClient("client_00", ds, local_epochs=2, batch_size=4, learning_rate=1e-3,
                             device=torch.device("cpu"), artifact_dir=str(tmp_path),
                             model_type="gat")
    state = {k: v.clone() for k, v in model.state_dict().items()}
    update = client.train_one_round(state, model, 1)
    assert update.num_samples == 5
    assert client.skipped_singleton_batches == 2


def test_fl_loop_manifest_run_records_provenance_and_selects_on_holdout(tmp_path):
    from src import fl_loop
    cfg = _small_cfg(tmp_path)
    fl_loop.run(copy.deepcopy(cfg))
    run = tmp_path / "pipeline_test"
    final = json.loads((run / "results" / "final_metrics.json").read_text())
    record = json.loads((run / "run_provenance.json").read_text())
    assert final["rounds_finalized"] == 1
    assert final["per_round_eval_split"] == "smoke_holdout_from_client_train"
    assert final["final_metrics_split"] == "not_evaluated"
    assert record["split"]["test_loaded"] is False and record["confirmatory"] is False
    assert record["config_resolved"]["blockchain"]["private_key"] == ""
    assert [c["num_graphs"] for c in record["split"]["clients"]] == [21, 13, 6]
    sel = run / "results" / "artifacts" / "global_model_selected.pt"
    permitted = {e["graph_id"] for e in load_split(SPLIT_DIR, "train")}
    from src.graph_data import split_record
    meta = prov.verify_warm_start(sel, split_record(SPLIT_DIR), permitted)
    assert meta["selected_on"] == "smoke_holdout_from_client_train"
    lc = json.loads((run / "results" / "vuln_lifecycle.json").read_text())
    inv = {r["graph_id"]: r for r in
           json.loads((SPLIT_DIR / "graph_inventory.json").read_text())["records"]}
    for e in lc.values():
        assert e["contract_hash"] == inv[e["function_id"]]["source_sha256"]


def test_fl_loop_refuses_unverified_warm_start_before_writing(tmp_path):
    from src import fl_loop
    cfg = _small_cfg(tmp_path)
    old = tmp_path / "old.pt"
    torch.save({"w": torch.ones(1)}, old)
    cfg["federated"]["init_checkpoint"] = str(old)
    with pytest.raises(prov.CheckpointProvenanceError):
        fl_loop.run(cfg)
    assert not (tmp_path / "pipeline_test").exists()
