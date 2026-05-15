"""Differential privacy: gradient clipping + Gaussian noise.

Standard DP-SGD (Abadi et al., 2016) at the per-update level. Applied after
local training, before the client commits its update to the aggregator.

Note: this is parameter-level DP applied to the model delta, not per-sample
gradient DP. That distinction matters for the privacy accountant if you
later add an Opacus-style accountant; here we just apply the mechanism and
report empirical utility loss.
"""

from __future__ import annotations

import torch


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
        noise_sigma: stddev of the Gaussian noise added to each parameter.
        generator: optional torch.Generator for reproducibility.
    """
    flat = torch.cat([t.flatten() for t in state_dict_delta.values()])
    total_norm = flat.norm(p=2)
    scale = (clip_norm / (total_norm + 1e-9)).clamp(max=1.0)

    out: dict[str, torch.Tensor] = {}
    for name, tensor in state_dict_delta.items():
        clipped = tensor * scale
        if noise_sigma > 0:
            noise = torch.empty_like(clipped).normal_(
                mean=0.0, std=noise_sigma, generator=generator
            )
            clipped = clipped + noise
        out[name] = clipped
    return out
