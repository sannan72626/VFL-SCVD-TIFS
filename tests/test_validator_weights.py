"""Validators derive aggregation weights instead of trusting the posted ones."""

from __future__ import annotations

import json
import os
import tempfile

import torch

from src.aggregator import FedAvgAggregator
from src.client import ClientUpdate
from src.hashing import hash_state_dict, hash_update_commitment
from src.mock_chain import MockPureChain
from src.secure_aggregation import SimulatedSecAgg
from src.trust_aggregator import KrumAggregator
from src.validator import Validator
from src.evidence_policy import HISTORICAL_EVIDENCE_POLICY


def _chain(tmp: str) -> MockPureChain:
    return MockPureChain(os.path.join(tmp, "chain.json"), num_validators=4, quorum=3)


def _commit(artifact_dir, chain, cid, state, n, round_=1, with_meta=True) -> ClientUpdate:
    meta = {"client_id": cid, "round": round_, "num_samples": n}
    torch.save(state, os.path.join(artifact_dir, f"round{round_:03d}_{cid}.pt"))
    if with_meta:
        with open(os.path.join(artifact_dir, f"round{round_:03d}_{cid}_meta.json"), "w") as f:
            json.dump(meta, f)
        h = hash_update_commitment(state, None, meta)
    else:
        h = hash_state_dict(state)
    chain.submit_update(round_, cid, h)
    return ClientUpdate(client_id=cid, round=round_, state_dict=state, update_hash=h,
                        num_samples=n)


def _two_clients(tmp, with_meta=True):
    artifact_dir = os.path.join(tmp, "artifacts")
    os.makedirs(artifact_dir)
    chain = _chain(tmp)
    updates = [
        _commit(artifact_dir, chain, "c1", {"w": torch.full((8,), 1.0)}, 100, with_meta=with_meta),
        _commit(artifact_dir, chain, "c2", {"w": torch.full((8,), 3.0)}, 300, with_meta=with_meta),
    ]
    return artifact_dir, chain, updates


def _post_weighted(chain, updates, weights, rule="weighted_fedavg"):
    """An aggregator that applies its own weights and posts a consistent hash."""
    accum = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in updates[0].state_dict.items()}
    for u in updates:
        for k in accum:
            accum[k] = accum[k] + u.state_dict[k].to(torch.float32) * weights[u.client_id]
    chain.submit_global(
        round_=1,
        global_model_hash=hash_state_dict(accum),
        aggregation_rule=rule,
        weights=weights,
        client_update_hashes={u.client_id: u.update_hash for u in updates},
        evidence_hash="",
    )


def test_honest_fedavg_weights_are_derived():
    with tempfile.TemporaryDirectory() as tmp:
        artifact_dir, chain, updates = _two_clients(tmp)
        agg = FedAvgAggregator(evidence_policy=HISTORICAL_EVIDENCE_POLICY)
        agg.commit_to_chain(agg.aggregate(updates, round_=1), chain)
        v = Validator("v0", artifact_dir, require_metadata=True, evidence_policy=HISTORICAL_EVIDENCE_POLICY).verify_round(1, chain)
        assert (v.verdict, v.weights_source) == ("OK", "derived")


def test_inflated_weights_with_consistent_hash_are_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        artifact_dir, chain, updates = _two_clients(tmp)
        _post_weighted(chain, updates, {"c1": 0.9, "c2": 0.1})
        v = Validator("v0", artifact_dir, evidence_policy=HISTORICAL_EVIDENCE_POLICY).verify_round(1, chain)
        assert (v.verdict, v.reason) == ("REJECT", "weights_mismatch")


def test_legacy_artifacts_fall_back_to_posted_weights():
    """Without committed n_i the same manipulation is accepted (historical behaviour)."""
    with tempfile.TemporaryDirectory() as tmp:
        artifact_dir, chain, updates = _two_clients(tmp, with_meta=False)
        _post_weighted(chain, updates, {"c1": 0.9, "c2": 0.1})
        v = Validator("v0", artifact_dir, evidence_policy=HISTORICAL_EVIDENCE_POLICY).verify_round(1, chain)
        assert (v.verdict, v.weights_source) == ("OK", "aggregator_supplied")
        strict = Validator("v1", artifact_dir, require_metadata=True, evidence_policy=HISTORICAL_EVIDENCE_POLICY).verify_round(1, chain)
        assert (strict.verdict, strict.reason) == ("REJECT", "missing_metadata:c1")


def test_tampered_metadata_breaks_the_client_commitment():
    with tempfile.TemporaryDirectory() as tmp:
        artifact_dir, chain, updates = _two_clients(tmp)
        agg = FedAvgAggregator(evidence_policy=HISTORICAL_EVIDENCE_POLICY)
        agg.commit_to_chain(agg.aggregate(updates, round_=1), chain)
        path = os.path.join(artifact_dir, "round001_c1_meta.json")
        with open(path, "w") as f:
            json.dump({"client_id": "c1", "round": 1, "num_samples": 900}, f)
        v = Validator("v0", artifact_dir, evidence_policy=HISTORICAL_EVIDENCE_POLICY).verify_round(1, chain)
        assert (v.verdict, v.reason) == ("REJECT", "client_hash_mismatch:c1")
        with open(path, "w") as f:
            json.dump({"client_id": "c2", "round": 1, "num_samples": 100}, f)
        v = Validator("v0", artifact_dir, evidence_policy=HISTORICAL_EVIDENCE_POLICY).verify_round(1, chain)
        assert (v.verdict, v.reason) == ("REJECT", "metadata_mismatch:c1")


def test_secagg_prescaled_round_is_verified_with_derived_weights():
    with tempfile.TemporaryDirectory() as tmp:
        artifact_dir = os.path.join(tmp, "artifacts")
        os.makedirs(artifact_dir)
        chain = _chain(tmp)
        sizes = [50, 700, 250]
        secagg = SimulatedSecAgg(num_clients=3, seed=42)
        g = torch.Generator().manual_seed(0)
        updates = []
        for i, n in enumerate(sizes):
            masked = secagg.mask_update({"w": torch.randn(64, generator=g)}, i, [0, 1, 2],
                                        scale=float(n))
            updates.append(_commit(artifact_dir, chain, f"client_{i:02d}", masked, n))
        agg = FedAvgAggregator(secagg_prescaled=True, evidence_policy=HISTORICAL_EVIDENCE_POLICY)
        agg.commit_to_chain(agg.aggregate(updates, round_=1), chain)
        assert chain.get_global(1).aggregation_rule == "secagg_prescaled_fedavg"
        v = Validator("v0", artifact_dir, require_metadata=True, evidence_policy=HISTORICAL_EVIDENCE_POLICY).verify_round(1, chain)
        assert (v.verdict, v.weights_source) == ("OK", "derived")


def _krum_round(tmp):
    artifact_dir = os.path.join(tmp, "artifacts")
    os.makedirs(artifact_dir)
    chain = _chain(tmp)
    g = torch.Generator().manual_seed(3)
    updates = []
    for i in range(5):
        w = torch.randn(32, generator=g) * 0.01 + (50.0 if i == 0 else 0.0)
        updates.append(_commit(artifact_dir, chain, f"client_{i:02d}", {"w": w}, 100))
    return artifact_dir, chain, updates


def test_krum_selection_is_recomputed_by_validators():
    with tempfile.TemporaryDirectory() as tmp:
        artifact_dir, chain, updates = _krum_round(tmp)
        agg = KrumAggregator(f=1)
        result = agg.aggregate(updates, round_=1)
        assert result.weights["client_00"] == 0.0
        agg.commit_to_chain(result, chain)
        v = Validator("v0", artifact_dir, krum_f=1, evidence_policy=HISTORICAL_EVIDENCE_POLICY).verify_round(1, chain)
        assert (v.verdict, v.weights_source) == ("OK", "derived")


def test_manipulated_krum_selection_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        artifact_dir, chain, updates = _krum_round(tmp)
        weights = {u.client_id: 0.0 for u in updates}
        for cid in ("client_00", "client_01", "client_02"):
            weights[cid] = 1.0 / 3.0
        _post_weighted(chain, updates, weights, rule="multi_krum")
        v = Validator("v0", artifact_dir, krum_f=1, evidence_policy=HISTORICAL_EVIDENCE_POLICY).verify_round(1, chain)
        assert (v.verdict, v.reason) == ("REJECT", "weights_mismatch")
