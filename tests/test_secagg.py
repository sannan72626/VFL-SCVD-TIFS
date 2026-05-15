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
