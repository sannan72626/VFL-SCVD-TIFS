"""Supported-mode guard: unsupported combinations are rejected before a run starts."""

from __future__ import annotations

import copy
import os
import tempfile

import pytest

from src.modes import (
    SECAGG_CAVEAT,
    UnsupportedModeError,
    mode_summary,
    refuse_existing_outputs,
    validate_config,
)

BASE = {
    "aggregation": {"rule": "fedavg", "f": 1},
    "privacy": {"dp_enabled": False, "secagg_enabled": False},
    "attack": {
        "client_attack_enabled": False,
        "attack_type": "sign_flip",
        "aggregator_dishonest": False,
    },
    "blockchain": {"backend": "mock"},
}


def _cfg(**sections):
    cfg = copy.deepcopy(BASE)
    for section, values in sections.items():
        cfg[section].update(values)
    return cfg


@pytest.mark.parametrize("rule", ["fltrust", "krum", "fltrust_ndss21"])
def test_robust_rules_with_secagg_are_rejected(rule):
    with pytest.raises(UnsupportedModeError, match="secagg_enabled"):
        validate_config(_cfg(aggregation={"rule": rule}, privacy={"secagg_enabled": True}))


def test_fedavg_with_secagg_is_supported_with_simulation_caveat():
    caveats = validate_config(_cfg(privacy={"secagg_enabled": True}))
    assert SECAGG_CAVEAT in caveats
    assert "no confidentiality" in SECAGG_CAVEAT
    summary = mode_summary(_cfg(privacy={"secagg_enabled": True}))
    assert summary["secure_aggregation"] == "simulated_masking_no_confidentiality"
    assert summary["lifecycle_backend"] == "mock_json_offchain"


def test_fltrust_ndss21_is_not_runnable_in_verifiable_loop():
    with pytest.raises(UnsupportedModeError, match="validators cannot recompute"):
        validate_config(_cfg(aggregation={"rule": "fltrust_ndss21"}))


def test_historical_fltrust_is_flagged():
    caveats = validate_config(_cfg(aggregation={"rule": "fltrust"}))
    assert any("HISTORICAL" in c for c in caveats)


@pytest.mark.parametrize("rule", ["krum", "fltrust"])
def test_dishonest_aggregator_requires_fedavg(rule):
    with pytest.raises(UnsupportedModeError, match="aggregator_dishonest"):
        validate_config(
            _cfg(aggregation={"rule": rule}, attack={"aggregator_dishonest": True})
        )


@pytest.mark.parametrize("attack", ["model_replacement", "backdoor"])
def test_unimplemented_client_attacks_are_rejected(attack):
    with pytest.raises(UnsupportedModeError, match="not applied"):
        validate_config(
            _cfg(attack={"client_attack_enabled": True, "attack_type": attack})
        )


def test_unknown_rule_and_dp_mechanism_are_rejected():
    with pytest.raises(UnsupportedModeError):
        validate_config(_cfg(aggregation={"rule": "median"}))
    with pytest.raises(UnsupportedModeError):
        validate_config(_cfg(privacy={"dp_enabled": True, "dp_mechanism": "opacus"}))


def test_legacy_dp_is_flagged_as_having_no_epsilon():
    caveats = validate_config(_cfg(privacy={"dp_enabled": True}))
    assert any("do not report epsilon" in c for c in caveats)
    assert mode_summary(_cfg(privacy={"dp_enabled": True}))["dp_mechanism"] == "legacy_batch_clip"


def test_refuse_existing_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        refuse_existing_outputs(os.path.join(tmp, "missing"))
        refuse_existing_outputs(tmp)  # exists but empty
        open(os.path.join(tmp, "final_metrics.json"), "w").close()
        with pytest.raises(FileExistsError):
            refuse_existing_outputs(tmp)


def test_fltrust_with_fixed_manifests_is_rejected():
    cfg = _cfg(aggregation={"rule": "fltrust"})
    cfg["dataset"] = {"loader": "function_graph_manifest"}
    with pytest.raises(UnsupportedModeError, match="function_graph_manifest"):
        validate_config(cfg)


@pytest.mark.parametrize("loader", ["smartbugs_function_graph", "smartbugs_graph"])
def test_legacy_graph_loaders_carry_a_split_caveat(loader):
    cfg = _cfg()
    cfg["dataset"] = {"loader": loader}
    assert any("legacy random graph-level" in c for c in validate_config(cfg))
    cfg["dataset"] = {"loader": "function_graph_manifest"}
    assert not any("legacy random graph-level" in c for c in validate_config(cfg))
