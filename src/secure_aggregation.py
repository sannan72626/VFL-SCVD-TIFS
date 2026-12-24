"""Simulated Secure Aggregation (Bonawitz et al. 2017).

This module provides SimulatedSecAgg, which reproduces the pairwise-mask
communication pattern of SecAgg without the full cryptographic machinery.
"""

from __future__ import annotations

import numpy as np
import torch


class SimulatedSecAgg:
    """
    Simulates the Bonawitz et al. 2017 SecAgg communication pattern.

    IMPORTANT — honest framing:
    This is a protocol-level simulation, NOT a cryptographic
    implementation, and it provides no confidentiality. Masks cancel in
    the unweighted sum as in the real protocol, but they come from a
    deterministic PRG seeded by the public config seed instead of
    Diffie-Hellman key agreement, so anyone holding the config can
    regenerate and remove them. Mask std is 1e-3, non-floating tensors
    are not masked, and there is no secret sharing or dropout recovery.
    Passing the cancellation tests shows arithmetic correctness only.

    Masks cancel only in the UNWEIGHTED sum. For a weighted aggregate
    sum_i w_i x_i each client must scale before masking (mask_update(...,
    scale=n_i)); applying w_i after masking leaves sum_i w_i m_i != 0
    whenever the weights differ.

    For a cryptographic implementation, see Bonawitz et al. (CCS 2017).
    """

    def __init__(self, num_clients: int, seed: int = 42):
        self.num_clients = num_clients
        self.seed = seed

    def _pairwise_mask(
        self,
        client_i: int,
        client_j: int,
        shape: tuple,
        sign: int,
    ) -> np.ndarray:
        """
        Deterministic mask for pair (i, j).
        Client i adds mask; client j subtracts same mask → cancel in sum.
        sign = +1 for i, -1 for j.
        """
        seed_ij = hash((min(client_i, client_j),
                        max(client_i, client_j), self.seed)) % (2 ** 31)
        rng = np.random.default_rng(seed_ij)
        return sign * rng.normal(0, 0.001, size=shape)

    def mask_update(
        self,
        update: dict[str, torch.Tensor],
        client_idx: int,
        all_client_indices: list[int],
        scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """
        Return scale * update with pairwise masks applied.
        For each other client j:
          if idx < j: add mask_ij  (client i is the "adder")
          if idx > j: subtract mask_ij (client i is the "subtractor")
        Masks cancel in the unweighted sum over all clients, so a weighted
        aggregate needs scale=n_i here and a division by N = sum n_i after
        summing (see aggregate_prescaled).

        Non-floating tensors (e.g. BatchNorm num_batches_tracked) are not
        masked: adding a float mask and casting back to an integer dtype
        truncates, so the masks would not cancel.
        """
        masked = {}
        for key, tensor in update.items():
            if not tensor.is_floating_point():
                if scale == 1.0:
                    masked[key] = tensor.detach().cpu().clone()
                else:
                    masked[key] = tensor.detach().cpu().to(torch.float32) * scale
                continue
            flat = tensor.cpu().numpy().flatten().astype(np.float32).copy()
            if scale != 1.0:
                flat = (flat.astype(np.float64) * scale).astype(np.float32)
            for j in all_client_indices:
                if j == client_idx:
                    continue
                sign = 1 if client_idx < j else -1
                mask = self._pairwise_mask(client_idx, j, flat.shape, sign)
                flat = flat + mask.astype(np.float32)
            masked[key] = torch.tensor(
                flat.reshape(tensor.shape), dtype=tensor.dtype
            )
        return masked

    def verify_cancellation(
        self,
        masked_updates: list[dict[str, torch.Tensor]],
        original_sum: dict[str, torch.Tensor],
    ) -> bool:
        """
        Test utility: verify that sum of masked updates == sum of originals.
        Uses this to confirm masks cancel correctly.
        """
        masked_sum: dict[str, torch.Tensor] = {}
        for key in masked_updates[0]:
            masked_sum[key] = sum(u[key] for u in masked_updates)
        for key in original_sum:
            if not torch.allclose(masked_sum[key], original_sum[key], atol=1e-4):
                return False
        return True


def aggregate_prescaled(
    masked_updates: list[dict[str, torch.Tensor]],
    total_samples: int,
) -> dict[str, torch.Tensor]:
    """FedAvg over updates masked with scale=n_i: (sum_i masked_i) / N.

    Shared by FedAvgAggregator and Validator so both perform the same
    float32 operations in the same order and obtain the same hash.
    """
    first = masked_updates[0]
    accum: dict[str, torch.Tensor] = {
        k: torch.zeros_like(v, dtype=torch.float32) for k, v in first.items()
    }
    for u in masked_updates:
        for k in accum:
            accum[k] = accum[k] + u[k].to(torch.float32)
    return {k: v / float(total_samples) for k, v in accum.items()}
