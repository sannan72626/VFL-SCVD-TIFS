"""Differential privacy: gradient clipping + Gaussian noise.

Three mechanisms:
1. Model-level DP (legacy): clip_and_noise() applied to the full update
   delta once per round (Geyer et al. 2017).  Gives large ε (no subsampling).

2. Batch-level clipping (HISTORICAL, "legacy_batch_clip"): clip_and_noise_grads()
   applied to model.parameters() after each backward pass. It clips the
   gradient of the batch-MEAN loss, not each example's gradient, and adds
   per-coordinate noise std sigma*C/sqrt(d) (total noise norm ~ sigma*C instead
   of the per-coordinate sigma*C that DP-SGD requires). Batches come from a
   shuffled fixed-size loader, not Poisson sampling. The epsilon values
   computed by scripts/compute_dp_epsilon_fn.py (6.60 for sigma=1, 2.27 for
   sigma=2) assume per-example clipping, sigma*C noise and Poisson sampling,
   so they do NOT apply to this mechanism.

3. Per-example DP-SGD ("dpsgd_per_example", Abadi et al. 2016, Alg. 1):
   poisson_sample_indices() + dp_sgd_grads(). Each example's gradient is
   clipped to C, N(0, sigma^2 C^2) noise is added to the clipped sum, and the
   result is divided by the expected batch size. BatchNorm is rejected because
   it couples examples within a batch and its running statistics are released
   without noise.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

import torch
import torch.nn as nn


def clip_and_noise_grads(
    parameters: Iterable[nn.Parameter],
    clip_norm: float,
    noise_sigma: float,
    generator: torch.Generator | None = None,
) -> None:
    """HISTORICAL: clip the batch gradient norm and add Gaussian noise in-place.

    This is not per-example DP-SGD and carries no (epsilon, delta) guarantee;
    kept unchanged so historical runs can be reproduced.

    Call after loss.backward() and before optimizer.step().
    Gradient noise std per coordinate = noise_sigma * clip_norm / sqrt(n_params).
    The privacy accountant uses SubsampleGaussianMechanism with
    q = batch_size / n_local_samples and T = n_local_steps * n_rounds.
    """
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return

    # Clip gradient norm (standard DP-SGD per-batch clipping)
    total_norm = torch.norm(
        torch.stack([p.grad.detach().norm(p=2) for p in params]), p=2
    )
    scale = (clip_norm / (total_norm + 1e-9)).clamp(max=1.0)
    for p in params:
        p.grad.detach().mul_(scale)

    # Add Gaussian noise calibrated to clip_norm
    n_params = sum(p.grad.numel() for p in params)
    per_coord_std = noise_sigma * clip_norm / math.sqrt(n_params)
    for p in params:
        noise = torch.empty_like(p.grad).normal_(mean=0.0, std=per_coord_std,
                                                  generator=generator)
        p.grad.detach().add_(noise)


def clip_and_noise(
    state_dict_delta: dict[str, torch.Tensor],
    clip_norm: float,
    noise_sigma: float,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Clip the L2 norm of the flattened delta, then add Gaussian noise.

    Args:
        state_dict_delta: dict of (param_name -> delta_tensor).
        clip_norm: max L2 norm of the flattened concatenation.
        noise_sigma: noise multiplier z; total noise L2 norm ~ z * clip_norm.
        generator: optional torch.Generator for reproducibility.
    """
    flat = torch.cat([t.flatten() for t in state_dict_delta.values()])
    total_norm = flat.norm(p=2)
    scale = (clip_norm / (total_norm + 1e-9)).clamp(max=1.0)

    out: dict[str, torch.Tensor] = {}
    for name, tensor in state_dict_delta.items():
        out[name] = tensor * scale

    if noise_sigma > 0:
        # Per-coordinate std so total noise L2 ~ noise_sigma * clip_norm
        n_params = sum(t.numel() for t in out.values())
        per_coord_std = noise_sigma * clip_norm / math.sqrt(n_params)
        for name in out:
            noise = torch.empty_like(out[name]).normal_(
                mean=0.0, std=per_coord_std, generator=generator
            )
            out[name] = out[name] + noise

    return out


def assert_dp_sgd_compatible(model: nn.Module) -> None:
    """Reject models whose layers mix examples within a batch."""
    bn = [
        name for name, m in model.named_modules()
        if isinstance(m, nn.modules.batchnorm._BatchNorm)
    ]
    if bn:
        raise ValueError(
            "per-example DP-SGD is incompatible with BatchNorm (layers: "
            + ", ".join(bn)
            + "): batch statistics couple examples and running statistics are "
            "released without noise. Replace them with GroupNorm/LayerNorm."
        )


def poisson_sample_indices(
    n: int, sample_rate: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Indices of a Poisson-sampled batch: each example kept with prob. sample_rate."""
    keep = torch.rand(n, generator=generator) < sample_rate
    return keep.nonzero(as_tuple=True)[0]


def dp_sgd_grads(
    model: nn.Module,
    examples: Sequence,
    per_example_loss: Callable[[nn.Module, object], torch.Tensor],
    clip_norm: float,
    noise_multiplier: float,
    expected_batch_size: float,
    generator: torch.Generator | None = None,
) -> None:
    """Set p.grad to the DP-SGD estimate (sum_i clip(g_i, C) + N(0, s^2 C^2 I)) / B.

    B is the expected batch size q*n (Poisson sampling), not the realised
    number of examples, as the privacy analysis requires. Gradients are
    computed one example at a time (microbatches of size 1).
    """
    params = [p for p in model.parameters() if p.requires_grad]
    summed = [torch.zeros_like(p) for p in params]
    for ex in examples:
        model.zero_grad(set_to_none=True)
        per_example_loss(model, ex).backward()
        grads = [
            p.grad.detach() if p.grad is not None else torch.zeros_like(p)
            for p in params
        ]
        norm = torch.sqrt(sum((g ** 2).sum() for g in grads))
        factor = (clip_norm / (norm + 1e-12)).clamp(max=1.0)
        for s, g in zip(summed, grads):
            s.add_(g * factor)

    std = noise_multiplier * clip_norm
    for p, s in zip(params, summed):
        if std > 0:
            s.add_(torch.empty_like(s).normal_(mean=0.0, std=std, generator=generator))
        p.grad = s / expected_batch_size
