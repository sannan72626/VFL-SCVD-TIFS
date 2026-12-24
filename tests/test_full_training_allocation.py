"""Exploratory protocol v1: full-training mode and family-atomic allocation (no training).

Manifest-only checks (load_graphs=False); no model is trained or scored and
val/test/fltrust_root are never opened.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from src import fgat_v3_federated as F
from src.modes import UnsupportedModeError, refuse_unimplemented_full_training, validate_config

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "data/splits/fgat_v3"
PROTO = ROOT / "exploratory_protocol_v1"
FROZEN = "df2c952b22692cf0bc02c51fdc3afa79d772b2a5e5c556392106723cabaf1718"
CONDS = ["centralized", "local_client_00", "local_client_01", "local_client_02", "fedavg"]
SMOKE = ROOT / "v3_integration/configs/smoke_fgat_v3_fedavg.yaml"


def cfg(name):
    return yaml.safe_load((PROTO / f"configs/{name}.yaml").read_text())


@pytest.fixture(scope="module")
def built():
    return F.build_v3_full_training_datasets(SPLIT, 3, 20261126, "all_clients",
                                             expected_assignment_sha256=FROZEN,
                                             load_graphs=False)


# ---- allocation ------------------------------------------------------------

def test_allocation_is_frozen_and_deterministic(built):
    again = F.build_v3_full_training_datasets(SPLIT, 3, 20261126, "all_clients", load_graphs=False)
    assert built["allocation"]["assignment_sha256"] == again["allocation"]["assignment_sha256"] == FROZEN
    assert built["client_of_row"] == again["client_of_row"]


def test_other_seed_gives_other_assignment():
    other = F.build_v3_full_training_datasets(SPLIT, 3, 1, "all_clients", load_graphs=False)
    assert other["allocation"]["assignment_sha256"] != FROZEN


def test_full_multiset_family_atomic_both_sources(built):
    train = F.read_manifest_v3(SPLIT, "train")["entries"]
    parts = built["parts"]
    assert [len(p) for p in parts] == [2469, 2454, 2453]
    assert Counter(e["function_id"] for p in parts for e in p) == Counter(e["function_id"] for e in train)
    assert sum(len(p) for p in parts) == len(train) == 7376
    assert Counter(e["label"] for p in parts for e in p) == {0: 6243, 1: 588, 2: 208, 3: 337}
    assert Counter(F.source_of(e["function_id"]) for p in parts for e in p) == \
        {"solidifi": 6874, "smartbugs_curated": 502}
    owner = {}
    for k, p in enumerate(parts):
        for e in p:
            assert owner.setdefault(e["family_id"], k) == k
    assert len(owner) == 88
    for p in parts:
        assert {F.source_of(e["function_id"]) for e in p} == {"solidifi", "smartbugs_curated"}


def test_no_hidden_subset_or_selection(built):
    assert built["selection"] is None and built["test"] is None
    assert built["info"]["manifests_opened"] == ["train", "client_train"]
    assert built["info"]["subset"] is None
    assert len(built["training_graph_ids"]) == 7376


def test_only_training_manifests_are_read(monkeypatch):
    seen = []
    real = F.read_manifest_v3
    monkeypatch.setattr(F, "read_manifest_v3", lambda d, n: (seen.append(n), real(d, n))[1])
    F.build_v3_full_training_datasets(SPLIT, 3, 20261126, "pooled", load_graphs=False)
    assert sorted(set(seen)) == ["client_train", "train"]


def test_views(built):
    pooled = F.build_v3_full_training_datasets(SPLIT, 3, 20261126, "pooled", load_graphs=False)
    assert [len(v) for v in pooled["views"]] == [7376]
    for k in range(3):
        one = F.build_v3_full_training_datasets(SPLIT, 3, 20261126, "client", k, load_graphs=False)
        assert [e["function_id"] for e in one["views"][0]] == \
            [e["function_id"] for e in built["parts"][k]]


def test_wrong_frozen_hash_and_short_cap_refused():
    with pytest.raises(F.V3IntegrationError, match="differs from the frozen"):
        F.build_v3_full_training_datasets(SPLIT, 3, 20261126, "all_clients",
                                          expected_assignment_sha256="0" * 64, load_graphs=False)
    with pytest.raises(F.V3IntegrationError, match="truncates the epoch"):
        F.build_v3_full_training_datasets(SPLIT, 3, 20261126, "pooled", batch_size=16,
                                          max_steps_per_round=460, load_graphs=False)
    F.build_v3_full_training_datasets(SPLIT, 3, 20261126, "pooled", batch_size=16,
                                      max_steps_per_round=461, load_graphs=False)
    with pytest.raises(F.V3IntegrationError, match="truncates the epoch"):
        F.build_v3_full_training_datasets(SPLIT, 3, 20261126, "all_clients", batch_size=16,
                                          max_steps_per_round=4, load_graphs=False)


def _e(fid, fam):
    return {"function_id": fid, "family_id": fam}


def test_tie_breaking_on_synthetic_families():
    ents = ([_e(f"a/{i}", "a1") for i in range(3)] + [_e(f"a/x{i}", "a2") for i in range(3)]
            + [_e("a/y", "a3")] + [_e("b/1", "b1"), _e("b/2", "b2")])
    cor, rec = F.family_source_stratified_allocation(ents, 2, 0)
    assert rec["strata_order"] == ["a", "b"]
    # a1/a2 (size 3) first, in rng order; a3 (size 1) then goes to the client
    # with fewer stratum rows, which is a tie -> fewer total rows -> lower index.
    fams = [r[1] for r in rec["assignment_order"]]
    assert set(fams[:2]) == {"a1", "a2"} and fams[2] == "a3"
    assert [r[3] for r in rec["assignment_order"][:3]] == [0, 1, 0]
    # stratum b: both clients have 0 b-rows; client 1 has fewer rows overall.
    assert rec["assignment_order"][3][3] == 1
    assert F.family_source_stratified_allocation(ents, 2, 0)[0] == cor


def test_family_spanning_sources_refused():
    with pytest.raises(F.V3IntegrationError, match="spans source datasets"):
        F.family_source_stratified_allocation([_e("a/1", "f"), _e("b/1", "f")], 2, 0)


# ---- modes -----------------------------------------------------------------

@pytest.mark.parametrize("name", CONDS)
def test_protocol_configs_validate_and_are_supported(name):
    c = cfg(name)
    caveats = validate_config(copy.deepcopy(c))
    assert any("full_training_v1" in x for x in caveats)
    refuse_unimplemented_full_training(c)  # implemented for the v3 loader: no raise
    other = copy.deepcopy(c)
    other["dataset"]["loader"] = "function_graph_manifest"
    with pytest.raises(UnsupportedModeError, match="not implemented"):
        refuse_unimplemented_full_training(other)


@pytest.mark.parametrize("mutate,match", [
    (lambda c: c["dataset"].__setitem__("subset", {"seed": 7, "max_train_graphs": 150}), "subset"),
    (lambda c: c["dataset"].__setitem__("selection_split", "val"), "selection_split"),
    (lambda c: c["dataset"].pop("selection_split"), "selection_split"),
    (lambda c: c["dataset"].__setitem__("evaluate_test", True), "evaluate_test"),
    (lambda c: c["dataset"].__setitem__("class_weights", "balanced_client_train"), "class_weights"),
    (lambda c: c["dataset"].__setitem__("class_weights", [1.0, 1.0, 1.0]), "class_weights"),
    (lambda c: c["dataset"].__setitem__("ownership", "evidence_unit_component"), "ownership"),
    (lambda c: c["dataset"].__setitem__("population", "other"), "population"),
    (lambda c: c["dataset"].pop("assignment_sha256"), "assignment_sha256"),
    (lambda c: c["dataset"].__setitem__("training_view", "client_03"), "training_view"),
    (lambda c: c["dataset"].__setitem__("training_view", "sometimes"), "training_view"),
    (lambda c: c["clients"].__setitem__("num_clients", 2), "num_clients"),
    (lambda c: c["clients"].__setitem__("size_fractions", [1, 1, 1]), "size_fractions"),
    (lambda c: c["clients"].__setitem__("participation_rate", 0.5), "participation_rate"),
    (lambda c: c["federated"].pop("max_steps_per_round"), "max_steps_per_round"),
])
def test_invalid_full_training_configs_refused(mutate, match):
    c = cfg("fedavg")
    mutate(c)
    with pytest.raises(UnsupportedModeError, match=match):
        validate_config(c)


def test_local_view_needs_single_client():
    c = cfg("local_client_01")
    c["clients"]["num_clients"] = 3
    with pytest.raises(UnsupportedModeError, match="num_clients must be 1"):
        validate_config(c)


def test_fl_loop_run_refuses_unsupported_population_before_writing(tmp_path, monkeypatch):
    from src import fl_loop
    monkeypatch.delenv("PURECHAIN_PRIVATE_KEY", raising=False)
    c = cfg("fedavg")
    c["dataset"]["loader"] = "function_graph_manifest"  # population on a non-v3 loader
    c["output_root"] = str(tmp_path / "runs")
    with pytest.raises(UnsupportedModeError):
        fl_loop.run(c)
    assert not (tmp_path / "runs").exists()


def test_smoke_config_unchanged_behaviour():
    c = yaml.safe_load(SMOKE.read_text())
    assert "population" not in c["dataset"] and c["dataset"]["subset"]["max_train_graphs"] == 150
    caveats = validate_config(copy.deepcopy(c))
    assert not any("full_training_v1" in x for x in caveats)
    refuse_unimplemented_full_training(c)  # does not raise


# ---- frozen artifacts --------------------------------------------------------

def test_frozen_files_match_recorded_hashes():
    rep = json.loads((PROTO / "allocation_report.json").read_text())
    for rel, sha in rep["files_written_sha256"].items():
        assert hashlib.sha256((PROTO / rel).read_bytes()).hexdigest() == sha
    hashes = json.loads((PROTO / "configs/CONFIG_HASHES.json").read_text())
    for name, rec in hashes["configs"].items():
        assert hashlib.sha256((ROOT / rec["path"]).read_bytes()).hexdigest() == rec["file_sha256"]
    assert rep["assignment_sha256"] == FROZEN
    assert all(cfg(n)["dataset"]["assignment_sha256"] == FROZEN for n in CONDS)


def test_class_weights_declared_once():
    w = [7376 / (4 * n) for n in (6243, 588, 208, 337)]
    for n in CONDS:
        assert cfg(n)["dataset"]["class_weights"] == w
