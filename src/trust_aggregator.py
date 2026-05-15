"""Trust-aware aggregators for Byzantine-robust FL.

FLTrustAggregator  — Wang et al. 2020 (cosine-similarity trust scoring)
KrumAggregator     — Blanchard et al. 2017 (multi-Krum distance selection)

Both return AggregationResult with the same fields as FedAvgAggregator
and expose the same commit_to_chain() interface, so fl_loop.py works
unchanged except for the aggregator-creation block.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .aggregator import AggregationResult
from .client import ClientUpdate
from .hashing import hash_state_dict


# ------------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------------

def _flatten(state_dict: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([v.to(torch.float32).flatten() for v in state_dict.values()])


def _aggregate_evidence(updates: Sequence[ClientUpdate]) -> tuple[dict | None, str]:
    """Aggregate evidence summaries; mirrors FedAvgAggregator logic."""
    if not any(u.evidence_summary is not None for u in updates):
        return None, ""
    from .hashing import hash_evidence
    node_score_sum: dict[int, float] = {}
    node_count: dict[int, int] = {}
    for u in updates:
        if u.evidence_summary:
            for nid, sc in zip(u.evidence_summary["top_node_ids"], u.evidence_summary["scores"]):
                node_score_sum[nid] = node_score_sum.get(nid, 0.0) + sc
                node_count[nid] = node_count.get(nid, 0) + 1
    if not node_count:
        return None, ""
    top5 = sorted(node_count, key=lambda n: -node_count[n])[:5]
    global_evidence = {
        "top_node_ids": top5,
        "scores": [round(node_score_sum[n] / node_count[n], 6) for n in top5],
    }
    return global_evidence, hash_evidence(global_evidence)


# ------------------------------------------------------------------
# FLTrust
# ------------------------------------------------------------------

class FLTrustAggregator:
    """FLTrust: Wang et al. 2020.

    The server holds a small clean root dataset (~50 contracts).  Each
    client update is scored by the cosine similarity of its gradient
    direction to the root gradient.  Updates with negative cosine are
    zeroed out (ReLU gate); remaining weights are renormalized.
    """

    def __init__(
        self,
        root_dataset,
        root_model: nn.Module,
        device: torch.device,
        model_type: str = "transformer",
    ):
        self.root_dataset = root_dataset
        self.root_model = root_model
        self.device = device
        self.model_type = model_type

    def compute_root_gradient(
        self,
        global_state: dict[str, torch.Tensor],
        model: nn.Module,
    ) -> dict[str, torch.Tensor]:
        """Train root model for 1 epoch on root_dataset starting from global_state.

        Returns delta = root_state - global_state (the root gradient direction).
        """
        model.load_state_dict(global_state)
        model.to(self.device)
        model.train()

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        if self.model_type == "gat":
            from torch_geometric.loader import DataLoader as PyGLoader
            loader = PyGLoader(self.root_dataset, batch_size=16, shuffle=True)
            for batch in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                logits, _ = model(batch.x, batch.edge_index, batch.batch)
                loss = criterion(logits, batch.y)
                loss.backward()
                optimizer.step()
        else:
            from .data import make_loader
            loader = make_loader(self.root_dataset, batch_size=16, shuffle=True)
            for input_ids, attention_mask, labels in loader:
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                labels = labels.to(self.device)
                optimizer.zero_grad()
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

        root_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return {k: root_state[k] - global_state[k].cpu() for k in root_state}

    def compute_trust_scores(
        self,
        updates: Sequence[ClientUpdate],
        global_state: dict[str, torch.Tensor],
        model: nn.Module,
    ) -> dict[str, float]:
        """Return normalized trust weights using ReLU-gated cosine similarity."""
        root_delta = self.compute_root_gradient(global_state, model)
        root_flat = _flatten(root_delta)

        raw: dict[str, float] = {}
        for u in updates:
            delta_i = {k: u.state_dict[k].cpu() - global_state[k].cpu() for k in u.state_dict}
            delta_flat = _flatten(delta_i)
            cos_sim = F.cosine_similarity(
                delta_flat.unsqueeze(0), root_flat.unsqueeze(0)
            ).item()
            raw[u.client_id] = max(0.0, cos_sim)

        total = sum(raw.values())
        if total < 1e-9:
            # All updates filtered — fall back to uniform weights.
            n = len(updates)
            return {u.client_id: 1.0 / n for u in updates}
        return {cid: s / total for cid, s in raw.items()}

    def aggregate(
        self,
        updates: Sequence[ClientUpdate],
        round_: int,
        global_state: dict[str, torch.Tensor] | None = None,
    ) -> AggregationResult:
        if not updates:
            raise ValueError("Cannot aggregate with no client updates.")
        if global_state is None:
            raise ValueError("FLTrustAggregator.aggregate() requires global_state.")

        weights = self.compute_trust_scores(updates, global_state, self.root_model)
        print(
            f"  FLTRUST  "
            + "  ".join(f"{c}={w:.3f}" for c, w in sorted(weights.items())),
            flush=True,
        )

        first = updates[0].state_dict
        accum: dict[str, torch.Tensor] = {
            k: torch.zeros_like(v, dtype=torch.float32) for k, v in first.items()
        }
        for u in updates:
            w = weights[u.client_id]
            for k in accum:
                accum[k] = accum[k] + u.state_dict[k].to(torch.float32) * w

        global_state_out = {k: v.clone() for k, v in accum.items()}
        actual_hash = hash_state_dict(global_state_out)
        global_evidence, evidence_hash = _aggregate_evidence(updates)

        return AggregationResult(
            round=round_,
            global_state=global_state_out,
            posted_hash=actual_hash,
            actual_hash=actual_hash,
            weights=weights,
            client_update_hashes={u.client_id: u.update_hash for u in updates},
            evidence_hash=evidence_hash,
            global_evidence=global_evidence,
        )

    def commit_to_chain(self, result: AggregationResult, chain) -> float:
        return chain.submit_global(
            round_=result.round,
            global_model_hash=result.posted_hash,
            aggregation_rule="fltrust",
            weights=result.weights,
            client_update_hashes=result.client_update_hashes,
            evidence_hash=result.evidence_hash,
        )


# ------------------------------------------------------------------
# Multi-Krum
# ------------------------------------------------------------------

class KrumAggregator:
    """Multi-Krum: Blanchard et al. 2017.

    Scores each update by the sum of its L2 distances to its
    n-f-2 nearest neighbours.  Selects the m updates with the
    smallest scores and averages them uniformly.
    """

    def __init__(self, f: int = 1, m: int | None = None):
        self.f = f   # Byzantine tolerance
        self.m = m   # updates to keep (default n - 2f)

    def _pairwise_distances(self, updates: Sequence[ClientUpdate]) -> list[list[float]]:
        flat = [_flatten(u.state_dict) for u in updates]
        n = len(flat)
        dists = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                d = (flat[i] - flat[j]).norm().item()
                dists[i][j] = dists[j][i] = d
        return dists

    def aggregate(
        self,
        updates: Sequence[ClientUpdate],
        round_: int,
        global_state: dict[str, torch.Tensor] | None = None,
    ) -> AggregationResult:
        if not updates:
            raise ValueError("Cannot aggregate with no client updates.")

        n = len(updates)
        f = self.f
        m = self.m if self.m is not None else max(1, n - 2 * f)
        m = max(1, min(m, n))
        k = max(1, n - f - 2)   # nearest-neighbour count for Krum score

        dists = self._pairwise_distances(updates)

        krum_scores: list[tuple[float, int]] = []
        for i in range(n):
            sorted_d = sorted(dists[i][j] for j in range(n) if j != i)
            krum_scores.append((sum(sorted_d[:k]), i))
        krum_scores.sort()

        selected_idx = [idx for _, idx in krum_scores[:m]]
        selected = [updates[i] for i in selected_idx]
        print(
            f"  KRUM selected ({m}/{n}): "
            + ", ".join(updates[i].client_id for i in selected_idx),
            flush=True,
        )

        w = 1.0 / len(selected)
        weights = {u.client_id: 0.0 for u in updates}
        for u in selected:
            weights[u.client_id] = w

        # Iterate ALL updates in original submission order (not just selected) so that
        # floating-point accumulation order matches the validator's recomputation exactly.
        # Non-selected clients contribute weight 0.0 → zero addition, same result.
        first = updates[0].state_dict
        accum: dict[str, torch.Tensor] = {
            k: torch.zeros_like(v, dtype=torch.float32) for k, v in first.items()
        }
        for u in updates:
            w_u = weights[u.client_id]
            for k in accum:
                accum[k] = accum[k] + u.state_dict[k].to(torch.float32) * w_u

        global_state_out = {k: v.clone() for k, v in accum.items()}
        actual_hash = hash_state_dict(global_state_out)
        # Aggregate evidence from ALL participants (validator does the same).
        global_evidence, evidence_hash = _aggregate_evidence(updates)

        return AggregationResult(
            round=round_,
            global_state=global_state_out,
            posted_hash=actual_hash,
            actual_hash=actual_hash,
            weights=weights,
            client_update_hashes={u.client_id: u.update_hash for u in updates},
            evidence_hash=evidence_hash,
            global_evidence=global_evidence,
        )

    def commit_to_chain(self, result: AggregationResult, chain) -> float:
        return chain.submit_global(
            round_=result.round,
            global_model_hash=result.posted_hash,
            aggregation_rule="multi_krum",
            weights=result.weights,
            client_update_hashes=result.client_update_hashes,
            evidence_hash=result.evidence_hash,
        )
