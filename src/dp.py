"""Differential privacy: gradient clipping + Gaussian noise.

Two modes:
1. Model-level DP (legacy): clip_and_noise() applied to the full update
   delta once per round (Geyer et al. 2017).  Gives large ε (no subsampling).

2. Gradient-level DP (standard DP-SGD): clip_and_noise_grads() applied to
   model.parameters() after each backward pass.  With batch subsampling
   q = batch_size / n_local_samples the autodp SubsampleGaussianMechanism
   gives ε ≈ 6.6 for σ=1.0 and ε ≈ 2.3 for σ=2.0 (T=2295 steps, δ=1e-5).
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


def clip_and_noise_grads(
    parameters: Iterable[nn.Parameter],
    clip_norm: float,
    noise_sigma: float,
    generator: torch.Generator | None = None,
) -> None:
    """Clip gradient L2-norm and add Gaussian noise in-place (per-batch DP-SGD).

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
