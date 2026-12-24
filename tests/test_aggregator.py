"""Aggregator correctness: weights sum to 1 and weighted average is correct."""

from __future__ import annotations

import torch

from src.aggregator import FedAvgAggregator
from src.client import ClientUpdate
from src.hashing import hash_state_dict
from src.evidence_policy import HISTORICAL_EVIDENCE_POLICY


def _make_update(client_id: str, value: float, n_samples: int, round_: int = 1) -> ClientUpdate:
    sd = {"weight": torch.full((4,), value, dtype=torch.float32)}
    return ClientUpdate(
        client_id=client_id,
        round=round_,
        state_dict=sd,
        update_hash=hash_state_dict(sd),
        num_samples=n_samples,
    )


def test_weights_sum_to_one_and_proportional_to_samples():
    updates = [_make_update("c1", 1.0, 100), _make_update("c2", 1.0, 300)]
    agg = FedAvgAggregator(dishonest=False, evidence_policy=HISTORICAL_EVIDENCE_POLICY)
    result = agg.aggregate(updates, round_=1)
    assert abs(sum(result.weights.values()) - 1.0) < 1e-6
    assert abs(result.weights["c1"] - 0.25) < 1e-6
    assert abs(result.weights["c2"] - 0.75) < 1e-6


def test_weighted_average_value():
    # 100 samples of 0.0 + 300 samples of 4.0 -> weighted mean = 3.0
    updates = [_make_update("c1", 0.0, 100), _make_update("c2", 4.0, 300)]
    agg = FedAvgAggregator(dishonest=False, evidence_policy=HISTORICAL_EVIDENCE_POLICY)
    result = agg.aggregate(updates, round_=1)
    assert torch.allclose(result.global_state["weight"], torch.full((4,), 3.0))
    assert result.posted_hash == result.actual_hash


def test_dishonest_aggregator_posts_wrong_hash():
    updates = [_make_update("c1", 1.0, 100), _make_update("c2", 1.0, 100)]
    agg = FedAvgAggregator(dishonest=True, perturbation_magnitude=0.05, evidence_policy=HISTORICAL_EVIDENCE_POLICY)
    result = agg.aggregate(updates, round_=1)
    assert result.posted_hash != result.actual_hash
