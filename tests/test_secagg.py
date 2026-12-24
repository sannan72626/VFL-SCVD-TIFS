"""Unit tests for SimulatedSecAgg pairwise masking."""

import torch

from src.secure_aggregation import SimulatedSecAgg


def test_masks_cancel_in_sum():
    secagg = SimulatedSecAgg(num_clients=3, seed=42)
    updates = [{"w": torch.randn(10)} for _ in range(3)]
    original_sum = {"w": sum(u["w"] for u in updates)}
    indices = [0, 1, 2]
    masked = [secagg.mask_update(u, i, indices) for i, u in enumerate(updates)]
    assert secagg.verify_cancellation(masked, original_sum), \
        "Masks did not cancel in summation"


def test_masked_update_differs_from_original():
    secagg = SimulatedSecAgg(num_clients=3, seed=42)
    update = {"w": torch.ones(10)}
    masked = secagg.mask_update(update, 0, [0, 1, 2])
    assert not torch.allclose(update["w"], masked["w"]), \
        "Masking had no effect"


# ---- weighted aggregation with unequal client sizes -----------------------

import os
import tempfile

from src.aggregator import FedAvgAggregator
from src.client import ClientUpdate
from src.secure_aggregation import aggregate_prescaled
from src.evidence_policy import HISTORICAL_EVIDENCE_POLICY

SIZES = [120, 3000, 45, 800, 1500]


def _client_states(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return [
        {
            "w": torch.randn(1000, generator=g),
            "b": torch.randn(7, generator=g),
            "num_batches_tracked": torch.tensor(15 - (i % 2), dtype=torch.long),
        }
        for i in range(len(SIZES))
    ]


def _exact_fedavg(states):
    total = sum(SIZES)
    return {
        k: sum(s[k].to(torch.float64) * (n / total) for s, n in zip(states, SIZES))
        for k in states[0]
    }


def test_weighting_after_masking_leaves_masks_uncancelled():
    """The historical path (mask, then weight by n_i/N) is not FedAvg."""
    secagg = SimulatedSecAgg(num_clients=len(SIZES), seed=42)
    states = _client_states()
    idx = list(range(len(SIZES)))
    masked = [secagg.mask_update(s, i, idx) for i, s in enumerate(states)]
    total = sum(SIZES)
    weighted = sum(m["w"].to(torch.float64) * (n / total) for m, n in zip(masked, SIZES))
    err = (weighted - _exact_fedavg(states)["w"]).abs().max().item()
    assert err > 1e-4


def test_prescaled_masks_cancel_in_weighted_fedavg():
    secagg = SimulatedSecAgg(num_clients=len(SIZES), seed=42)
    states = _client_states()
    idx = list(range(len(SIZES)))
    masked = [
        secagg.mask_update(s, i, idx, scale=float(n))
        for i, (s, n) in enumerate(zip(states, SIZES))
    ]
    # Masking still changes each individual update.
    assert not torch.allclose(masked[0]["w"], states[0]["w"] * SIZES[0])
    agg = aggregate_prescaled(masked, sum(SIZES))
    exact = _exact_fedavg(states)
    for k in ("w", "b", "num_batches_tracked"):
        assert torch.allclose(agg[k].to(torch.float64), exact[k], atol=1e-5), k


def test_integer_buffers_are_not_masked_or_truncated():
    secagg = SimulatedSecAgg(num_clients=3, seed=42)
    upd = {"num_batches_tracked": torch.tensor(15, dtype=torch.long)}
    out = [secagg.mask_update(upd, i, [0, 1, 2]) for i in range(3)]
    assert all(o["num_batches_tracked"].item() == 15 for o in out)
    assert all(o["num_batches_tracked"].dtype == torch.long for o in out)


def test_fedavg_aggregator_secagg_prescaled_matches_exact_fedavg():
    secagg = SimulatedSecAgg(num_clients=len(SIZES), seed=7)
    states = _client_states(seed=1)
    idx = list(range(len(SIZES)))
    updates = [
        ClientUpdate(
            client_id=f"client_{i:02d}",
            round=1,
            state_dict=secagg.mask_update(s, i, idx, scale=float(n)),
            update_hash="",
            num_samples=n,
        )
        for i, (s, n) in enumerate(zip(states, SIZES))
    ]
    result = FedAvgAggregator(secagg_prescaled=True, evidence_policy=HISTORICAL_EVIDENCE_POLICY).aggregate(updates, round_=1)
    exact = _exact_fedavg(states)
    assert torch.allclose(result.global_state["w"].to(torch.float64), exact["w"], atol=1e-5)
    assert abs(sum(result.weights.values()) - 1.0) < 1e-12
