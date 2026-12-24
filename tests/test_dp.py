"""DP mechanisms: per-example DP-SGD vs. the historical batch-level clipping."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from src import dp


def _examples(n=6, d=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(d, generator=g) * 5, torch.tensor(i % 2)) for i in range(n)]


def _loss(model, ex):
    x, y = ex
    return nn.functional.cross_entropy(model(x.unsqueeze(0)), y.view(1), reduction="sum")


def test_zero_noise_dpsgd_equals_mean_of_clipped_per_example_grads():
    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    examples = _examples()
    C, B = 0.5, 4.0
    expected = [torch.zeros_like(p) for p in model.parameters()]
    norms = []
    for ex in examples:
        model.zero_grad()
        _loss(model, ex).backward()
        grads = [p.grad.clone() for p in model.parameters()]
        norm = torch.sqrt(sum((g ** 2).sum() for g in grads))
        norms.append(norm.item())
        for e, gr in zip(expected, grads):
            e.add_(gr * min(1.0, C / norm.item()))
    assert max(norms) > C > min(norms)  # both clipped and unclipped examples
    dp.dp_sgd_grads(model, examples, _loss, clip_norm=C, noise_multiplier=0.0,
                    expected_batch_size=B)
    for p, e in zip(model.parameters(), expected):
        assert torch.allclose(p.grad, e / B, atol=1e-6)


def test_dpsgd_noise_std_is_sigma_c_over_expected_batch_size():
    model = nn.Linear(200, 100)
    sigma, C, B = 2.0, 1.5, 4.0
    dp.dp_sgd_grads(model, [], _loss, clip_norm=C, noise_multiplier=sigma,
                    expected_batch_size=B, generator=torch.Generator().manual_seed(1))
    std = torch.cat([p.grad.flatten() for p in model.parameters()]).std().item()
    assert std == pytest.approx(sigma * C / B, rel=0.02)


def test_legacy_batch_clip_noise_is_sqrt_d_too_small():
    model = nn.Linear(200, 100)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    sigma, C = 2.0, 1.5
    dp.clip_and_noise_grads(model.parameters(), clip_norm=C, noise_sigma=sigma,
                            generator=torch.Generator().manual_seed(1))
    flat = torch.cat([p.grad.flatten() for p in model.parameters()])
    d = flat.numel()
    assert flat.std().item() == pytest.approx(sigma * C / math.sqrt(d), rel=0.02)
    # Total noise norm ~ sigma*C: DP-SGD needs per-coordinate std sigma*C.
    assert flat.norm().item() == pytest.approx(sigma * C, rel=0.02)


def test_batchnorm_models_are_rejected_for_dpsgd():
    with pytest.raises(ValueError, match="BatchNorm"):
        dp.assert_dp_sgd_compatible(nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4)))
    dp.assert_dp_sgd_compatible(nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4)))


def test_poisson_sampling_rate():
    g = torch.Generator().manual_seed(0)
    sizes = [len(dp.poisson_sample_indices(1000, 0.05, g)) for _ in range(200)]
    assert sum(sizes) / len(sizes) == pytest.approx(50, rel=0.05)
    assert len(set(sizes)) > 1  # batch size varies, unlike a fixed-size loader
