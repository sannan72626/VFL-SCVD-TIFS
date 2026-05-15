"""Federated aggregator.

Performs sample-weighted FedAvg over the client updates, then commits the
global model hash, the per-client update hashes, and the aggregation
weights to the on-chain ModelRegistry.

If `dishonest=True`, the aggregator distributes the honest model M but
posts H(M') for some perturbed M'. This is the failure case that the
verifiable-aggregation protocol must catch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from . import attacks as attack_mod
from .client import ClientUpdate
from .hashing import hash_state_dict
from .mock_chain import MockPureChain


@dataclass
class AggregationResult:
    round: int
    global_state: dict[str, torch.Tensor]
    posted_hash: str           # what the aggregator wrote on-chain
    actual_hash: str           # the hash of what it actually distributed
    weights: dict[str, float]
    client_update_hashes: dict[str, str]
    evidence_hash: str = ""
    global_evidence: dict | None = None


class FedAvgAggregator:
    """Sample-weighted FedAvg with optional dishonesty."""

    def __init__(self, dishonest: bool = False, perturbation_magnitude: float = 0.01):
        self.dishonest = dishonest
        self.perturbation_magnitude = perturbation_magnitude

    def aggregate(
        self,
        updates: Sequence[ClientUpdate],
        round_: int,
        global_state: dict[str, torch.Tensor] | None = None,
    ) -> AggregationResult:
        if not updates:
            raise ValueError("Cannot aggregate with no client updates.")

        total = sum(u.num_samples for u in updates)
        weights = {u.client_id: u.num_samples / total for u in updates}

        # Initialize accumulator with zeros of the right shape.
        first = updates[0].state_dict
        accum: dict[str, torch.Tensor] = {
            k: torch.zeros_like(v, dtype=torch.float32) for k, v in first.items()
        }
        for u in updates:
            w = weights[u.client_id]
            for k in accum:
                accum[k] = accum[k] + u.state_dict[k].to(torch.float32) * w

        # The model the aggregator actually distributes to clients next round.
        global_state = {k: v.clone() for k, v in accum.items()}
        actual_hash = hash_state_dict(global_state)

        # Optionally lie about the hash on-chain.
        if self.dishonest:
            tampered = attack_mod.perturb_state_dict(
                global_state, magnitude=self.perturbation_magnitude
            )
            posted_hash = hash_state_dict(tampered)
        else:
            posted_hash = actual_hash

        # Evidence aggregation (GAT mode: any client has evidence_summary set).
        global_evidence = None
        evidence_hash = ""
        if any(u.evidence_summary is not None for u in updates):
            from .hashing import hash_evidence
            node_score_sum: dict[int, float] = {}
            node_count: dict[int, int] = {}
            for u in updates:
                if u.evidence_summary:
                    for nid, sc in zip(
                        u.evidence_summary["top_node_ids"],
                        u.evidence_summary["scores"],
                    ):
                        node_score_sum[nid] = node_score_sum.get(nid, 0.0) + sc
                        node_count[nid] = node_count.get(nid, 0) + 1
            if node_count:
                top5 = sorted(node_count, key=lambda n: -node_count[n])[:5]
                global_evidence = {
                    "top_node_ids": top5,
                    "scores": [
                        round(node_score_sum[n] / node_count[n], 6) for n in top5
                    ],
                }
                evidence_hash = hash_evidence(global_evidence)

        return AggregationResult(
            round=round_,
            global_state=global_state,
            posted_hash=posted_hash,
            actual_hash=actual_hash,
            weights=weights,
            client_update_hashes={u.client_id: u.update_hash for u in updates},
            evidence_hash=evidence_hash,
            global_evidence=global_evidence,
        )

    def commit_to_chain(self, result: AggregationResult, chain: MockPureChain) -> float:
        return chain.submit_global(
            round_=result.round,
            global_model_hash=result.posted_hash,
            aggregation_rule="weighted_fedavg",
            weights=result.weights,
            client_update_hashes=result.client_update_hashes,
            evidence_hash=result.evidence_hash,
        )
