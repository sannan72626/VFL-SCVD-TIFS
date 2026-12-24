"""Warm-start checkpoints are accepted only with a matching provenance sidecar."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src import provenance as prov

SPLIT = {"manifests": {"train": "t" * 64, "val": "v" * 64, "test": "s" * 64}}
RUN = {"split": SPLIT, "source": {"snapshot_sha256": "src"}, "seed": 1}
TRAIN_IDS = {"g1", "g2", "g3"}
HISTORICAL = prov.ROOT / "outputs" / "paper1" / "best_slither_function_gat.pt"


def _ckpt(tmp_path, ids=("g1", "g2"), selected_on="val") -> Path:
    p = tmp_path / "model.pt"
    prov.save_checkpoint({"w": torch.ones(3)}, p, RUN, list(ids), selected_on)
    return p


def _edit_sidecar(p: Path, **changes) -> None:
    side = prov.sidecar_path(p)
    meta = json.loads(side.read_text())
    meta.update(changes)
    side.write_text(json.dumps(meta))


def test_valid_checkpoint_is_accepted(tmp_path):
    meta = prov.verify_warm_start(_ckpt(tmp_path), SPLIT, TRAIN_IDS)
    assert meta["training_graph_ids"] == ["g1", "g2"]


def test_checkpoint_without_sidecar_is_rejected(tmp_path):
    p = tmp_path / "old.pt"
    torch.save({"w": torch.ones(3)}, p)
    with pytest.raises(prov.CheckpointProvenanceError, match="no provenance sidecar"):
        prov.verify_warm_start(p, SPLIT, TRAIN_IDS)


def test_modified_checkpoint_is_rejected(tmp_path):
    p = _ckpt(tmp_path)
    torch.save({"w": torch.zeros(3)}, p)
    with pytest.raises(prov.CheckpointProvenanceError, match="does not match sidecar"):
        prov.verify_warm_start(p, SPLIT, TRAIN_IDS)


def test_checkpoint_from_other_split_is_rejected(tmp_path):
    p = _ckpt(tmp_path)
    _edit_sidecar(p, split={"manifests": {**SPLIT["manifests"], "test": "x" * 64}})
    with pytest.raises(prov.CheckpointProvenanceError, match="different test manifest"):
        prov.verify_warm_start(p, SPLIT, TRAIN_IDS)


def test_checkpoint_trained_on_non_training_graphs_is_rejected(tmp_path):
    p = _ckpt(tmp_path, ids=("g1", "val_graph"))
    with pytest.raises(prov.CheckpointProvenanceError, match="outside the permitted"):
        prov.verify_warm_start(p, SPLIT, TRAIN_IDS)


def test_edited_training_id_list_is_rejected(tmp_path):
    p = _ckpt(tmp_path)
    _edit_sidecar(p, training_graph_ids=["g1"])
    with pytest.raises(prov.CheckpointProvenanceError, match="inconsistent"):
        prov.verify_warm_start(p, SPLIT, TRAIN_IDS)


def test_checkpoint_selected_on_test_is_rejected(tmp_path):
    p = _ckpt(tmp_path, selected_on="test")
    with pytest.raises(prov.CheckpointProvenanceError, match="selected on test"):
        prov.verify_warm_start(p, SPLIT, TRAIN_IDS)


@pytest.mark.skipif(not HISTORICAL.is_file(), reason="historical checkpoint not present")
def test_historical_checkpoint_is_rejected():
    with pytest.raises(prov.CheckpointProvenanceError, match="no provenance sidecar"):
        prov.verify_warm_start(HISTORICAL, SPLIT, TRAIN_IDS)


def test_redact_config_blanks_private_key():
    cfg = {"blockchain": {"private_key": "secret"}}
    assert prov.redact_config(cfg)["blockchain"]["private_key"] == ""
    assert cfg["blockchain"]["private_key"] == "secret"


def test_source_snapshot_lists_this_module():
    snap = prov.source_snapshot()
    assert "src/provenance.py" in snap["files"]
    assert len(snap["snapshot_sha256"]) == 64


def test_source_snapshot_excludes_run_outputs_and_vendored_code():
    files = prov.source_snapshot()["files"]
    assert not [f for f in files if f.startswith(("phase2a/runs/", "outputs/", "data/smartbugs_repo/"))]
    assert "phase2a/configs/smoke_fgat_fedavg.yaml" in files
    assert "data/build_graph_dataset.py" in files
