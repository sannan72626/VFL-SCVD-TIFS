"""Trust-aware aggregators for Byzantine-robust FL.

FLTrustAggregator        — HISTORICAL FLTrust variant used for the reported runs
FLTrustNDSS21Aggregator  — FLTrust as in Cao et al. (NDSS 2021)
KrumAggregator           — Blanchard et al. 2017 (multi-Krum distance selection)

All return AggregationResult with the same fields as FedAvgAggregator
and expose the same commit_to_chain() interface, so fl_loop.py works
unchanged except for the aggregator-creation block.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .aggregator import AggregationResult
from .client import ClientUpdate
from .hashing import hash_state_dict
from .model_dispatch import graph_forward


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
    """HISTORICAL FLTrust variant (kept unchanged to reproduce reported runs).

    Each client update is scored by the cosine similarity of its delta to the
    root delta; negative scores are zeroed (ReLU) and the rest renormalised.
    It deviates from Cao et al. (NDSS 2021), see FLTrustNDSS21Aggregator:
      - client updates are not rescaled to the root update's norm;
      - the global model is the trust-weighted average of full client
        states rather than global + aggregated update;
      - if every trust score is zero it falls back to uniform weights
        instead of leaving the model unchanged;
      - cosine similarity includes BatchNorm buffers;
      - root training (1 epoch, batch 16, no class weights) differs from
        client training, and fl_loop draws the root data from client_00.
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
                logits, _ = graph_forward(model, batch)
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
# FLTrust (Cao et al., NDSS 2021)
# ------------------------------------------------------------------

def check_root_disjoint(root_keys: Iterable[str], *other_key_sets: Iterable[str]) -> None:
    """Raise ValueError if a root sample also appears in client or test data."""
    root = set(root_keys)
    for keys in other_key_sets:
        overlap = root & set(keys)
        if overlap:
            raise ValueError(
                f"root dataset overlaps other data in {len(overlap)} samples, "
                f"e.g. {sorted(overlap)[:3]}"
            )


def fltrust_combine(
    client_deltas: dict[str, dict[str, torch.Tensor]],
    root_delta: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, float], dict[str, float]]:
    """FLTrust aggregation rule (Cao et al., NDSS 2021).

    TS_i = ReLU(cos(g_i, g_0))
    g_i' = g_i * ||g_0|| / ||g_i||
    g    = sum_i TS_i g_i' / sum_i TS_i, or 0 if every TS_i is 0

    Deltas cover trainable parameters only. Returns (g, TS_i, c_i) where
    c_i are the effective coefficients with g = sum_i c_i g_i.
    """
    keys = list(root_delta.keys())

    def flat(d: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([d[k].to(torch.float32).flatten() for k in keys])

    root_flat = flat(root_delta)
    root_norm = root_flat.norm().item()
    trust: dict[str, float] = {}
    scaled: dict[str, float] = {}
    for cid, delta in client_deltas.items():
        delta_flat = flat(delta)
        norm = delta_flat.norm().item()
        if norm == 0.0 or root_norm == 0.0:
            trust[cid] = 0.0
        else:
            cos_sim = F.cosine_similarity(
                delta_flat.unsqueeze(0), root_flat.unsqueeze(0)
            ).item()
            trust[cid] = max(0.0, cos_sim)
        scaled[cid] = trust[cid] * root_norm / norm if trust[cid] > 0 else 0.0

    total = sum(trust.values())
    coeff = {cid: (c / total if total > 0 else 0.0) for cid, c in scaled.items()}
    out = {k: torch.zeros_like(root_delta[k], dtype=torch.float32) for k in keys}
    for cid, delta in client_deltas.items():
        if coeff[cid] == 0.0:
            continue
        for k in keys:
            out[k] = out[k] + delta[k].to(torch.float32) * coeff[cid]
    return out, trust, coeff


class FLTrustNDSS21Aggregator:
    """FLTrust as specified by Cao et al. (NDSS 2021).

    Differences from the historical FLTrustAggregator:
      - client updates are deltas from the current global model, rescaled to
        the root delta's norm before weighting (fltrust_combine);
      - the new global model is global + aggregated delta, and it is left
        unchanged when every trust score is zero;
      - trust scores and norms use trainable parameters only; buffers such as
        BatchNorm running statistics are averaged with the normalised trust
        scores (the paper does not cover buffers);
      - the root model is trained like a client (Adam, same learning rate,
        epochs, batch size and class weights);
      - the root data must be disjoint from client and test data
        (check_root_disjoint).

    Validators cannot recompute this rule (modes.validate_config rejects it
    in the FL loop).
    """

    def __init__(
        self,
        root_dataset,
        root_model: nn.Module,
        device: torch.device,
        model_type: str = "gat",
        learning_rate: float = 1e-3,
        local_epochs: int = 1,
        batch_size: int = 32,
        class_weights: torch.Tensor | None = None,
    ):
        self.root_dataset = root_dataset
        self.root_model = root_model
        self.device = device
        self.model_type = model_type
        self.learning_rate = learning_rate
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.class_weights = class_weights

    def compute_root_delta(
        self,
        global_state: dict[str, torch.Tensor],
        model: nn.Module,
    ) -> dict[str, torch.Tensor]:
        """Train on the root data exactly as a non-DP client would; return the delta."""
        model.load_state_dict(global_state)
        model.to(self.device)
        model.train()

        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss(
            weight=self.class_weights.to(self.device)
            if self.class_weights is not None else None
        )

        for _ in range(self.local_epochs):
            if self.model_type == "gat":
                from .graph_data import make_graph_loader
                loader = make_graph_loader(
                    self.root_dataset, batch_size=self.batch_size, shuffle=True
                )
                for batch in loader:
                    batch = batch.to(self.device)
                    optimizer.zero_grad()
                    logits, _ = graph_forward(model, batch)
                    criterion(logits, batch.y).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
            else:
                from .data import make_loader
                loader = make_loader(self.root_dataset, batch_size=self.batch_size, shuffle=True)
                for input_ids, attention_mask, labels in loader:
                    optimizer.zero_grad()
                    logits = model(input_ids.to(self.device), attention_mask.to(self.device))
                    criterion(logits, labels.to(self.device)).backward()
                    optimizer.step()

        root_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return {k: root_state[k] - global_state[k].cpu() for k in root_state}

    def aggregate(
        self,
        updates: Sequence[ClientUpdate],
        round_: int,
        global_state: dict[str, torch.Tensor] | None = None,
    ) -> AggregationResult:
        if global_state is None:
            raise ValueError("FLTrustNDSS21Aggregator.aggregate() requires global_state.")
        root_delta = self.compute_root_delta(global_state, self.root_model)
        param_keys = [k for k, _ in self.root_model.named_parameters()]
        return self.aggregate_with_root_delta(
            updates, round_, global_state, root_delta, param_keys
        )

    def aggregate_with_root_delta(
        self,
        updates: Sequence[ClientUpdate],
        round_: int,
        global_state: dict[str, torch.Tensor],
        root_delta: dict[str, torch.Tensor],
        param_keys: Sequence[str],
    ) -> AggregationResult:
        if not updates:
            raise ValueError("Cannot aggregate with no client updates.")
        base = {k: v.detach().cpu().to(torch.float32) for k, v in global_state.items()}
        client_deltas = {
            u.client_id: {k: u.state_dict[k].to(torch.float32) - base[k] for k in param_keys}
            for u in updates
        }
        delta, trust, coeff = fltrust_combine(
            client_deltas, {k: root_delta[k] for k in param_keys}
        )
        print(
            "  FLTRUST-NDSS21  "
            + "  ".join(f"{c}=TS{trust[c]:.3f}/c{coeff[c]:.3f}" for c in sorted(trust)),
            flush=True,
        )

        total_trust = sum(trust.values())
        global_state_out: dict[str, torch.Tensor] = {}
        for k, v in base.items():
            if k in delta:
                global_state_out[k] = v + delta[k]
            elif total_trust > 0:
                acc = torch.zeros_like(v)
                for u in updates:
                    acc = acc + u.state_dict[k].to(torch.float32) * (
                        trust[u.client_id] / total_trust
                    )
                global_state_out[k] = acc
            else:
                global_state_out[k] = v.clone()

        actual_hash = hash_state_dict(global_state_out)
        global_evidence, evidence_hash = _aggregate_evidence(updates)
        return AggregationResult(
            round=round_,
            global_state=global_state_out,
            posted_hash=actual_hash,
            actual_hash=actual_hash,
            weights=coeff,
            client_update_hashes={u.client_id: u.update_hash for u in updates},
            evidence_hash=evidence_hash,
            global_evidence=global_evidence,
        )

    def commit_to_chain(self, result: AggregationResult, chain) -> float:
        return chain.submit_global(
            round_=result.round,
            global_model_hash=result.posted_hash,
            aggregation_rule="fltrust_ndss21",
            weights=result.weights,
            client_update_hashes=result.client_update_hashes,
            evidence_hash=result.evidence_hash,
        )


# ------------------------------------------------------------------
# Multi-Krum
# ------------------------------------------------------------------

def multi_krum_select(
    states: Sequence[dict[str, torch.Tensor]], f: int, m: int | None = None
) -> list[int]:
    """Indices of the m states with the lowest Krum scores, best first.

    Shared by KrumAggregator and Validator so validators recompute the
    selection instead of trusting the weights the aggregator posts.
    """
    n = len(states)
    m = m if m is not None else max(1, n - 2 * f)
    m = max(1, min(m, n))
    k = max(1, n - f - 2)   # nearest-neighbour count for Krum score

    flat = [_flatten(s) for s in states]
    dists = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = (flat[i] - flat[j]).norm().item()
            dists[i][j] = dists[j][i] = d

    krum_scores: list[tuple[float, int]] = []
    for i in range(n):
        sorted_d = sorted(dists[i][j] for j in range(n) if j != i)
        krum_scores.append((sum(sorted_d[:k]), i))
    krum_scores.sort()
    return [idx for _, idx in krum_scores[:m]]


def multi_krum_weights(
    states: Sequence[dict[str, torch.Tensor]],
    client_ids: Sequence[str],
    f: int,
    m: int | None = None,
) -> tuple[dict[str, float], list[int]]:
    """Uniform weight 1/|S| on the Multi-Krum selection S, 0.0 elsewhere."""
    selected_idx = multi_krum_select(states, f, m)
    w = 1.0 / len(selected_idx)
    weights = {cid: 0.0 for cid in client_ids}
    for i in selected_idx:
        weights[client_ids[i]] = w
    return weights, selected_idx


class KrumAggregator:
    """Multi-Krum: Blanchard et al. 2017.

    Scores each update by the sum of its L2 distances to its
    n-f-2 nearest neighbours.  Selects the m updates with the
    smallest scores and averages them uniformly.
    """

    def __init__(self, f: int = 1, m: int | None = None):
        self.f = f   # Byzantine tolerance
        self.m = m   # updates to keep (default n - 2f)

    def aggregate(
        self,
        updates: Sequence[ClientUpdate],
        round_: int,
        global_state: dict[str, torch.Tensor] | None = None,
    ) -> AggregationResult:
        if not updates:
            raise ValueError("Cannot aggregate with no client updates.")

        weights, selected_idx = multi_krum_weights(
            [u.state_dict for u in updates],
            [u.client_id for u in updates],
            self.f,
            self.m,
        )
        print(
            f"  KRUM selected ({len(selected_idx)}/{len(updates)}): "
            + ", ".join(updates[i].client_id for i in selected_idx),
            flush=True,
        )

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
