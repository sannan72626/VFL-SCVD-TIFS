"""Attack utilities for the threat-model experiments.

Two classes of attack are simulated:

  Client-side (malicious clients):
    - random      replace update with random tensors of matching shape
    - noise       add high-variance noise on top of the honest update
    - sign_flip   negate the update
    - label_flip  applied earlier inside the client's training loop

  Aggregator-side:
    - dishonest_global  the aggregator distributes model M but commits
                        H(M') to the on-chain ModelRegistry, where M' is
                        a perturbed version of M. Validators must detect
                        the mismatch and reject the round.

The attacks are intentionally simple — the trust-aware defense is journal
work. This slice's contribution is *detection of the aggregator attack*
through hash-commitment verification.
"""

from __future__ import annotations

import torch


def apply_client_attack(
    update: dict[str, torch.Tensor],
    attack_type: str,
    rng: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    if attack_type == "random":
        return {k: torch.randn_like(v) for k, v in update.items()}
    if attack_type == "noise":
        return {k: v + torch.randn_like(v) * 5.0 for k, v in update.items()}
    if attack_type == "sign_flip":
        return {k: -v for k, v in update.items()}
    if attack_type == "model_replacement":
        return {k: v * 10.0 for k, v in update.items()}
    if attack_type == "backdoor":
        target = 0.5
        return {k: v + (target - v) * 0.3 for k, v in update.items()}
    # label_flip is handled at the data level, not here.
    return update


def perturb_state_dict(state_dict: dict[str, torch.Tensor], magnitude: float = 0.01) -> dict[str, torch.Tensor]:
    """Used by the dishonest aggregator: returns a slightly different model
    whose hash will not match the honest one.
    """
    return {k: v + torch.randn_like(v) * magnitude for k, v in state_dict.items()}
