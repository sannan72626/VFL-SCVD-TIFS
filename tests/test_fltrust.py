"""FLTrust (Cao et al., NDSS 2021) aggregation rule vs. the historical variant."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.client import ClientUpdate
from src.trust_aggregator import (
    FLTrustAggregator,
    FLTrustNDSS21Aggregator,
    check_root_disjoint,
    fltrust_combine,
)

GLOBAL = {"w": torch.zeros(4), "bn.running_mean": torch.zeros(2)}
ROOT_DELTA = {"w": torch.tensor([1.0, 0.0, 0.0, 0.0])}


def _update(cid, w_delta, running_mean):
    state = {"w": GLOBAL["w"] + torch.tensor(w_delta), "bn.running_mean": torch.tensor(running_mean)}
    return ClientUpdate(client_id=cid, round=1, state_dict=state, update_hash="", num_samples=10)


def _ndss21():
    return FLTrustNDSS21Aggregator(root_dataset=[], root_model=nn.Linear(1, 1),
                                   device=torch.device("cpu"))


def test_updates_are_rescaled_to_root_norm_and_negative_cosine_is_excluded():
    deltas = {
        "small": {"w": torch.tensor([0.5, 0.5, 0.0, 0.0])},
        "huge": {"w": torch.tensor([100.0, 100.0, 0.0, 0.0])},
        "flip": {"w": torch.tensor([-5.0, 0.0, 0.0, 0.0])},
    }
    agg, trust, coeff = fltrust_combine(deltas, ROOT_DELTA)
    assert trust["flip"] == 0.0 and coeff["flip"] == 0.0
    assert trust["small"] == pytest.approx(trust["huge"])
    # Same direction, so after norm normalisation both contribute equally:
    # g = unit([1, 1]) * ||g0|| = [0.7071, 0.7071].
    assert torch.allclose(agg["w"], torch.tensor([0.70710678, 0.70710678, 0.0, 0.0]), atol=1e-6)
    assert coeff["huge"] * 20000 ** 0.5 == pytest.approx(coeff["small"] * 0.5 ** 0.5)


def test_zero_total_trust_leaves_global_model_unchanged():
    updates = [_update("a", [-1.0, 0, 0, 0], [5.0, 5.0]), _update("b", [0, -2.0, 0, 0], [7.0, 7.0])]
    result = _ndss21().aggregate_with_root_delta(updates, 1, GLOBAL, ROOT_DELTA, ["w"])
    assert torch.equal(result.global_state["w"], GLOBAL["w"])
    assert torch.equal(result.global_state["bn.running_mean"], GLOBAL["bn.running_mean"])
    assert all(c == 0.0 for c in result.weights.values())


def test_historical_variant_falls_back_to_uniform_average():
    updates = [_update("a", [-1.0, 0, 0, 0], [5.0, 5.0]), _update("b", [0, -2.0, 0, 0], [7.0, 7.0])]
    hist = FLTrustAggregator(root_dataset=[], root_model=nn.Linear(1, 1), device=torch.device("cpu"))
    hist.compute_root_gradient = lambda gs, m: {"w": ROOT_DELTA["w"],
                                                "bn.running_mean": torch.zeros(2)}
    result = hist.aggregate(updates, 1, global_state=GLOBAL)
    assert result.weights == {"a": 0.5, "b": 0.5}
    assert torch.allclose(result.global_state["w"], torch.tensor([-0.5, -1.0, 0.0, 0.0]))


def test_new_global_is_global_plus_delta_and_buffers_use_trust_weights():
    g = {"w": torch.tensor([1.0, 1.0, 1.0, 1.0]), "bn.running_mean": torch.zeros(2)}
    ups = [
        ClientUpdate("a", 1, {"w": g["w"] + torch.tensor([2.0, 0, 0, 0]),
                              "bn.running_mean": torch.tensor([1.0, 1.0])}, "", 10),
        ClientUpdate("b", 1, {"w": g["w"] - torch.tensor([2.0, 0, 0, 0]),
                              "bn.running_mean": torch.tensor([9.0, 9.0])}, "", 10),
    ]
    result = _ndss21().aggregate_with_root_delta(ups, 1, g, ROOT_DELTA, ["w"])
    assert torch.allclose(result.global_state["w"], torch.tensor([2.0, 1.0, 1.0, 1.0]))
    assert torch.allclose(result.global_state["bn.running_mean"], torch.tensor([1.0, 1.0]))


def test_root_dataset_must_be_disjoint():
    check_root_disjoint(["r1", "r2"], ["c1", "c2"], ["t1"])
    with pytest.raises(ValueError, match="overlaps"):
        check_root_disjoint(["r1", "c2"], ["c1", "c2"], ["t1"])
