"""Federated client.

A client owns a local dataset, runs local SGD for `local_epochs`, optionally
applies DP to the resulting state-dict delta, optionally behaves maliciously
(label flip during training, or update tampering after training), then
commits its update hash to the on-chain UpdateRegistry and writes the full
update artifact to off-chain storage (the local filesystem).
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from . import attacks as attack_mod
from . import dp as dp_mod
from .data import SolidityTokenDataset, make_loader
from .hashing import hash_state_dict
from .mock_chain import MockPureChain


@dataclass
class ClientUpdate:
    """What the aggregator and validators consume after a client commits."""
    client_id: str
    round: int
    state_dict: dict[str, torch.Tensor]   # honest or tampered, depending
    update_hash: str
    num_samples: int
    evidence_summary: dict | None = None


class FederatedClient:
    def __init__(
        self,
        client_id: str,
        dataset,
        local_epochs: int,
        batch_size: int,
        learning_rate: float,
        device: torch.device,
        is_malicious: bool = False,
        attack_type: str = "sign_flip",
        dp_enabled: bool = False,
        dp_clip_norm: float = 1.0,
        dp_noise_sigma: float = 0.0,
        artifact_dir: str = "outputs/results/artifacts",
        class_weights: torch.Tensor | None = None,
        model_type: str = "transformer",
        secagg_enabled: bool = False,
        num_clients: int = 1,
        secagg_seed: int = 42,
    ):
        self.client_id = client_id
        self.dataset = dataset
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.device = device
        self.is_malicious = is_malicious
        self.attack_type = attack_type
        self.dp_enabled = dp_enabled
        self.dp_clip_norm = dp_clip_norm
        self.dp_noise_sigma = dp_noise_sigma
        self.artifact_dir = artifact_dir
        self.class_weights = class_weights
        self.model_type = model_type
        self.secagg_enabled = secagg_enabled
        self.num_clients = num_clients
        self.fedprox_mu = 0.0  # set externally if FedProx is enabled
        self._client_idx = int(client_id.split("_")[1])
        if secagg_enabled:
            from .secure_aggregation import SimulatedSecAgg
            self._secagg = SimulatedSecAgg(num_clients, secagg_seed)
        else:
            self._secagg = None
        os.makedirs(artifact_dir, exist_ok=True)

    # ---- public API -------------------------------------------------------

    def train_one_round(
        self, global_state: dict[str, torch.Tensor], model: nn.Module, round_: int
    ) -> ClientUpdate:
        """Run local epochs and return a committed ClientUpdate."""
        model.load_state_dict(global_state)
        model.to(self.device)
        model.train()

        optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss(
            weight=self.class_weights.to(self.device)
            if self.class_weights is not None else None
        )

        if self.model_type == "gat":
            from .graph_data import make_graph_loader
            loader = make_graph_loader(self.dataset, batch_size=self.batch_size, shuffle=True)
        else:
            loader = make_loader(self.dataset, batch_size=self.batch_size, shuffle=True)

        global_params = {k: v.to(self.device).detach() for k, v in global_state.items()} \
            if self.fedprox_mu > 0 else None
        for _ in range(self.local_epochs):
            self._train_one_epoch(model, loader, optimizer, criterion, global_params)

        local_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # DP is now applied per-gradient-step in _train_one_epoch via
        # dp_mod.clip_and_noise_grads() — no post-training delta perturbation.

        # Malicious tampering applied last so it cannot be DP-canceled.
        if self.is_malicious and self.attack_type in {"random", "noise", "sign_flip"}:
            tampered_delta = {k: local_state[k] - global_state[k].cpu() for k in local_state}
            tampered_delta = attack_mod.apply_client_attack(tampered_delta, self.attack_type)
            local_state = {k: global_state[k].cpu() + tampered_delta[k] for k in local_state}

        # SecAgg: apply pairwise masks so aggregator sees masked sum only.
        # Masks cancel in summation; individual updates are hidden from aggregator.
        if self._secagg is not None:
            all_indices = list(range(self.num_clients))
            local_state = self._secagg.mask_update(local_state, self._client_idx, all_indices)

        # GAT: collect evidence and use combined hash; Transformer: plain state hash.
        if self.model_type == "gat":
            from .hashing import hash_gat_update
            evidence_summary = self._collect_evidence_summary(model, loader)
            update_hash = hash_gat_update(local_state, evidence_summary)
            evidence_path = os.path.join(
                self.artifact_dir, f"round{round_:03d}_{self.client_id}_evidence.json"
            )
            with open(evidence_path, "w") as _f:
                json.dump(evidence_summary, _f)
        else:
            evidence_summary = None
            update_hash = hash_state_dict(local_state)

        artifact_path = os.path.join(
            self.artifact_dir, f"round{round_:03d}_{self.client_id}.pt"
        )
        torch.save(local_state, artifact_path)

        return ClientUpdate(
            client_id=self.client_id,
            round=round_,
            state_dict=local_state,
            update_hash=update_hash,
            num_samples=len(self.dataset),
            evidence_summary=evidence_summary,
        )

    def commit_to_chain(self, update: ClientUpdate, chain: MockPureChain) -> float:
        return chain.submit_update(update.round, update.client_id, update.update_hash)

    # ---- internals --------------------------------------------------------

    def _fedprox_penalty(self, model: nn.Module, global_params: dict) -> torch.Tensor:
        """FedProx proximal term: (mu/2) * ||w_local - w_global||^2."""
        penalty = torch.tensor(0.0, device=self.device)
        for name, param in model.named_parameters():
            if name in global_params:
                penalty = penalty + ((param - global_params[name]) ** 2).sum()
        return (self.fedprox_mu / 2.0) * penalty

    def _train_one_epoch(
        self,
        model: nn.Module,
        loader,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
        global_params: dict | None = None,
    ) -> None:
        if self.model_type == "gat":
            for batch in loader:
                batch = batch.to(self.device)
                labels = batch.y
                if self.is_malicious and self.attack_type == "label_flip":
                    labels = (labels + 1) % 4
                optimizer.zero_grad()
                logits, _ = model(batch.x, batch.edge_index, batch.batch)
                loss = criterion(logits, labels)
                if global_params is not None:
                    loss = loss + self._fedprox_penalty(model, global_params)
                loss.backward()
                if self.dp_enabled:
                    dp_mod.clip_and_noise_grads(
                        model.parameters(),
                        clip_norm=self.dp_clip_norm,
                        noise_sigma=self.dp_noise_sigma,
                    )
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        else:
            for input_ids, attention_mask, labels in loader:
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                labels = labels.to(self.device)

                if self.is_malicious and self.attack_type == "label_flip":
                    labels = (labels + 1) % 4

                optimizer.zero_grad()
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
                if global_params is not None:
                    loss = loss + self._fedprox_penalty(model, global_params)
                loss.backward()
                if self.dp_enabled:
                    dp_mod.clip_and_noise_grads(
                        model.parameters(),
                        clip_norm=self.dp_clip_norm,
                        noise_sigma=self.dp_noise_sigma,
                    )
                optimizer.step()

    def _collect_evidence_summary(self, model: nn.Module, loader) -> dict:
        """Aggregate top-attention nodes from local data for the evidence commitment."""
        model.eval()
        node_freq: Counter = Counter()
        node_score_sum: dict[int, float] = {}
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                _, evidence = model(batch.x, batch.edge_index, batch.batch)
                for nid, sc in zip(evidence["top_node_ids"], evidence["scores"]):
                    node_freq[nid] += 1
                    node_score_sum[nid] = node_score_sum.get(nid, 0.0) + sc
        if not node_freq:
            return {"top_node_ids": [0], "scores": [0.0]}
        top5 = [nid for nid, _ in node_freq.most_common(5)]
        return {
            "top_node_ids": top5,
            "scores": [round(node_score_sum[n] / node_freq[n], 6) for n in top5],
        }
