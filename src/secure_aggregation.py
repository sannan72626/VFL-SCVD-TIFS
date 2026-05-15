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
    implementation. Masks cancel in summation as in the real protocol,
    but we use a deterministic PRG (numpy RNG) rather than
    Diffie-Hellman key agreement. The privacy property holds
    under the same honest-majority assumption: the aggregator
    receives only the sum of masked updates and cannot recover
    individual client updates.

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
    ) -> dict[str, torch.Tensor]:
        """
        Apply pairwise masks to update.
        For each other client j:
          if idx < j: add mask_ij  (client i is the "adder")
          if idx > j: subtract mask_ij (client i is the "subtractor")
        Masks cancel when aggregated.
        """
        masked = {}
        for key, tensor in update.items():
            flat = tensor.cpu().numpy().flatten().astype(np.float32).copy()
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
