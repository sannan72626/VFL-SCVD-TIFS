"""Validator end-to-end: verdict is OK on honest aggregation, REJECT on tampered."""

from __future__ import annotations

import os
import tempfile

import torch

from src.aggregator import FedAvgAggregator
from src.client import ClientUpdate
from src.hashing import hash_state_dict
from src.mock_chain import MockPureChain
from src.validator import Validator
from src.evidence_policy import HISTORICAL_EVIDENCE_POLICY


def _make_update_and_save(
    client_id: str, value: float, n_samples: int, round_: int, artifact_dir: str
) -> ClientUpdate:
    sd = {"weight": torch.full((8,), value, dtype=torch.float32)}
    update_hash = hash_state_dict(sd)
    path = os.path.join(artifact_dir, f"round{round_:03d}_{client_id}.pt")
    torch.save(sd, path)
    return ClientUpdate(
        client_id=client_id,
        round=round_,
        state_dict=sd,
        update_hash=update_hash,
        num_samples=n_samples,
    )


def _setup_round(tmpdir: str, dishonest: bool):
    artifact_dir = os.path.join(tmpdir, "artifacts")
    os.makedirs(artifact_dir, exist_ok=True)
    chain = MockPureChain(
        ledger_path=os.path.join(tmpdir, "chain.json"),
        num_validators=4,
        quorum=3,
    )

    updates = [
        _make_update_and_save("c1", 1.0, 100, round_=1, artifact_dir=artifact_dir),
        _make_update_and_save("c2", 3.0, 300, round_=1, artifact_dir=artifact_dir),
    ]
    for u in updates:
        chain.submit_update(u.round, u.client_id, u.update_hash)

    aggregator = FedAvgAggregator(dishonest=dishonest, evidence_policy=HISTORICAL_EVIDENCE_POLICY)
    result = aggregator.aggregate(updates, round_=1)
    aggregator.commit_to_chain(result, chain)
    return chain, artifact_dir, result


def test_validator_accepts_honest_aggregation():
    with tempfile.TemporaryDirectory() as tmpdir:
        chain, artifact_dir, result = _setup_round(tmpdir, dishonest=False)
        v = Validator("v0", artifact_dir=artifact_dir, evidence_policy=HISTORICAL_EVIDENCE_POLICY)
        verdict = v.verify_round(1, chain)
        assert verdict.verdict == "OK"
        assert verdict.recomputed_hash == result.actual_hash


def test_validator_rejects_dishonest_aggregator():
    with tempfile.TemporaryDirectory() as tmpdir:
        chain, artifact_dir, result = _setup_round(tmpdir, dishonest=True)
        v = Validator("v0", artifact_dir=artifact_dir, evidence_policy=HISTORICAL_EVIDENCE_POLICY)
        verdict = v.verify_round(1, chain)
        assert verdict.verdict == "REJECT"
        assert verdict.reason == "global_hash_mismatch"
        assert verdict.recomputed_hash != verdict.reported_hash


def test_validator_rejects_tampered_client_artifact():
    with tempfile.TemporaryDirectory() as tmpdir:
        chain, artifact_dir, _ = _setup_round(tmpdir, dishonest=False)
        # Tamper with client c1's artifact after it was committed.
        path = os.path.join(artifact_dir, "round001_c1.pt")
        torch.save({"weight": torch.full((8,), 99.0)}, path)
        v = Validator("v0", artifact_dir=artifact_dir, evidence_policy=HISTORICAL_EVIDENCE_POLICY)
        verdict = v.verify_round(1, chain)
        assert verdict.verdict == "REJECT"
        assert "client_hash_mismatch" in verdict.reason


def test_finalize_with_quorum():
    with tempfile.TemporaryDirectory() as tmpdir:
        chain, artifact_dir, _ = _setup_round(tmpdir, dishonest=False)
        # 3 OK + 1 REJECT — quorum is 3, so the round finalizes.
        for vid in ["v0", "v1", "v2"]:
            v = Validator(vid, artifact_dir=artifact_dir, evidence_policy=HISTORICAL_EVIDENCE_POLICY)
            verdict = v.verify_round(1, chain)
            v.commit_verdict(verdict, chain)
        # Manually push a REJECT verdict from a hypothetical Byzantine validator.
        chain.submit_verdict(1, "v3", "REJECT", "deadbeef" * 8, "deadbeef" * 8)
        outcome = chain.finalize_round(1)
        assert outcome.finalized is True
        assert outcome.num_ok == 3
        assert outcome.num_reject == 1


def test_finalize_below_quorum_rejects():
    with tempfile.TemporaryDirectory() as tmpdir:
        chain, artifact_dir, _ = _setup_round(tmpdir, dishonest=True)
        for vid in ["v0", "v1", "v2", "v3"]:
            v = Validator(vid, artifact_dir=artifact_dir, evidence_policy=HISTORICAL_EVIDENCE_POLICY)
            verdict = v.verify_round(1, chain)
            v.commit_verdict(verdict, chain)
        outcome = chain.finalize_round(1)
        assert outcome.finalized is False
        assert outcome.num_reject >= 3
