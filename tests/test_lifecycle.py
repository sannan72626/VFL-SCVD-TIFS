"""Lifecycle store: transition checks, duplicate rejection and prediction binding."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import pytest

from src.lifecycle import (
    LifecycleState,
    MockLifecycleChain,
    hash_prediction_evidence,
    prediction_evidence_record,
    resolve_contract_source,
)
from src.splits import SOLIDIFI_ROOT

C_HASH = "ab" * 32
M_HASH = "cd" * 32


def _chain(tmp):
    return MockLifecycleChain(os.path.join(tmp, "vuln_lifecycle.json"))


def test_transitions_follow_the_state_machine():
    with tempfile.TemporaryDirectory() as tmp:
        lc = _chain(tmp)
        eid = lc.report_vuln(C_HASH, 1, "", 1, 90.0, function_id="f", model_hash=M_HASH)
        with pytest.raises(ValueError, match="requires VERIFIED"):
            lc.patch_vuln(eid, "00" * 32)
        with pytest.raises(ValueError, match="requires PATCHED"):
            lc.close_vuln(eid, "00" * 32)
        lc.verify_vuln(eid, 3)
        with pytest.raises(ValueError, match="requires REPORTED"):
            lc.verify_vuln(eid, 3)
        lc.patch_vuln(eid, "11" * 32)
        lc.close_vuln(eid, "22" * 32)
        assert lc.entries[eid].state == LifecycleState.CLOSED
        with pytest.raises(KeyError):
            lc.verify_vuln("ff" * 32, 3)


def test_duplicate_reports_are_rejected_not_overwritten():
    with tempfile.TemporaryDirectory() as tmp:
        lc = _chain(tmp)
        eid = lc.report_vuln(C_HASH, 1, "", 1, 90.0)
        lc.verify_vuln(eid, 3)
        with pytest.raises(ValueError, match="duplicate"):
            lc.report_vuln(C_HASH, 2, "", 1, 50.0)
        assert lc.entries[eid].state == LifecycleState.VERIFIED


def test_entry_id_binds_function_and_model():
    legacy = MockLifecycleChain._make_id(C_HASH, 4)
    expected = hashlib.sha256(bytes.fromhex(C_HASH) + (4).to_bytes(32, "big")).hexdigest()
    assert legacy == expected
    ids = {
        MockLifecycleChain._make_id(C_HASH, 4, "fn_a", M_HASH),
        MockLifecycleChain._make_id(C_HASH, 4, "fn_b", M_HASH),
        MockLifecycleChain._make_id(C_HASH, 4, "fn_a", "ef" * 32),
        legacy,
    }
    assert len(ids) == 4


def test_pre_phase1_json_still_loads():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "vuln_lifecycle.json")
        old = {
            "x": {
                "entry_id": "x", "contract_hash": C_HASH, "vuln_class": 2,
                "evidence_hash": "", "round": 3, "confidence": 80.0,
                "state": "VERIFIED", "patched_hash": "", "audit_hash": "",
                "reported_at": 1.0, "verified_at": 2.0, "patched_at": 0.0,
                "closed_at": 0.0, "quorum_count": 4,
            }
        }
        with open(path, "w") as f:
            json.dump(old, f)
        e = MockLifecycleChain(path).entries["x"]
        assert (e.function_id, e.model_hash) == ("", "")
        assert e.backend == "mock_json_offchain"
        assert e.verification_basis == "aggregation_round_quorum"


def test_prediction_evidence_hash_depends_on_prediction():
    base = prediction_evidence_record("fn", 1, M_HASH, 2, [0.1, 0.2, 0.6, 0.1],
                                      {"top_node_ids": [3], "scores": [0.4]})
    other = prediction_evidence_record("fn", 1, M_HASH, 2, [0.1, 0.2, 0.6, 0.1],
                                       {"top_node_ids": [4], "scores": [0.4]})
    assert hash_prediction_evidence(base) != hash_prediction_evidence(other)


@pytest.mark.skipif(not Path("data/solidifi_repo/buggy_contracts").is_dir(),
                    reason="local SolidiFI checkout not present")
def test_contract_stems_resolve_to_sources():
    p = resolve_contract_source("solidifi_overflow_underflow_buggy_1")
    assert p is not None and p.parent.name == "Overflow-Underflow"
    p = resolve_contract_source("arithmetic_BECToken")
    assert p is not None and p.name == "BECToken.sol"
    assert resolve_contract_source("no_such_contract") is None


@pytest.mark.skipif(not SOLIDIFI_ROOT.is_dir(), reason="SolidiFI sources not present")
def test_label0_source_hash_is_the_parsed_file_not_the_named_one():
    from src.lifecycle import contract_source_hash
    from src.splits import resolve_source
    r = resolve_source("solidifi_tod_buggy_1", original_label=0)
    parsed = hashlib.sha256(r["source_path"].read_bytes()).hexdigest()
    assert contract_source_hash("solidifi_tod_buggy_1", original_label=0) == parsed
    assert r["source_path"] != r["nominal_source_path"]
