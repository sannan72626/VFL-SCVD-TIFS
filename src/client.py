"""Federated client.

A client owns a local dataset, runs local training for `local_epochs`
(optionally with DP applied to each gradient step, see dp.py), optionally
behaves maliciously (label flip during training, or update tampering after
training), then commits hash_update_commitment(state, evidence, metadata) to
the on-chain UpdateRegistry and writes the update, evidence and metadata
artifacts to off-chain storage (the local filesystem).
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
from .hashing import hash_update_commitment
from .mock_chain import MockPureChain
from .model_dispatch import evidence_status as model_evidence_status
from .model_dispatch import graph_forward, node_evidence_available

# Batch-exposure record schema. Each record describes one batch drawn from the
# client's loader in one round:
#   completed                  optimizer.step() returned for this batch
#   failed                     an exception was raised between zero_grad and
#                              step; the exception is re-raised
#   skipped_singleton          one-graph batch skipped because of BatchNorm
#   discarded_budget_exhausted drawn, then dropped because the step cap was hit
# function_ids / model_input_sha256 are taken from the batch and the client's
# manifest entries; they are None where the data path carries no identifiers
# (token datasets, historical graph datasets). They are never reconstructed.
EXPOSURE_SCHEMA = "batch_exposure_v1"
EXPOSURE_STATUSES = ("completed", "failed", "skipped_singleton", "discarded_budget_exhausted")


@dataclass
class ClientUpdate:
    """What the aggregator and validators consume after a client commits."""
    client_id: str
    round: int
    state_dict: dict[str, torch.Tensor]   # honest or tampered, depending
    update_hash: str
    num_samples: int
    evidence_summary: dict | None = None
    # None: historical semantics (evidence present for GAT models, absent for
    # token models). A string: the model has no node evidence; the status is
    # part of the committed metadata.
    evidence_status: str | None = None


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
        dp_mechanism: str = "legacy_batch_clip",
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
        self.dp_mechanism = dp_mechanism
        self.artifact_dir = artifact_dir
        self.class_weights = class_weights
        self.model_type = model_type
        self.secagg_enabled = secagg_enabled
        self.num_clients = num_clients
        self.fedprox_mu = 0.0  # set externally if FedProx is enabled
        self.skipped_singleton_batches = 0
        # Optional cap on optimizer steps per round (None = full local epochs).
        self.max_steps_per_round: int | None = None
        self.round_log: list[dict] = []
        # Batch exposure (v3 guard repair): one record per batch drawn from the
        # loader in the current round, written at the step boundary from the
        # batch already in hand (no extra iteration, no RNG). status is
        # "completed" only after optimizer.step() returned; see _expose().
        self.exposure_log: list[dict] = []
        # Training loss of each completed step in the current round (the
        # batch's mean weighted loss as optimised, read after step()). Kept
        # apart from exposure_log and round_log, whose records are unchanged.
        self.batch_losses: list[dict] = []
        self._exposure_round = 0
        self._exposure_epoch = 0
        ents = getattr(dataset, "entries", None)
        self._model_input_by_fid = {
            e["function_id"]: e["model_input_sha256"] for e in ents
            if isinstance(e, dict) and "function_id" in e and "model_input_sha256" in e
        } if isinstance(ents, list) else {}
        self._steps = 0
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
        self._steps = 0
        self._examples = 0
        self.exposure_log = []
        self.batch_losses = []
        self._exposure_round = round_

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
        per_example_dp = self.dp_enabled and self.dp_mechanism == "dpsgd_per_example"
        if per_example_dp:
            dp_mod.assert_dp_sgd_compatible(model)
        epochs_started = 0
        for _ in range(self.local_epochs):
            if self._budget_exhausted():
                break
            epochs_started += 1
            self._exposure_epoch = epochs_started
            if per_example_dp:
                self._train_one_epoch_dpsgd(model, optimizer, global_params)
            else:
                self._train_one_epoch(model, loader, optimizer, criterion, global_params)

        local_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # DP is applied per gradient step during training (legacy batch clipping
        # in _train_one_epoch, or per-example DP-SGD in _train_one_epoch_dpsgd).

        # Malicious tampering applied last so it cannot be DP-canceled.
        if self.is_malicious and self.attack_type in {"random", "noise", "sign_flip"}:
            tampered_delta = {k: local_state[k] - global_state[k].cpu() for k in local_state}
            tampered_delta = attack_mod.apply_client_attack(tampered_delta, self.attack_type)
            local_state = {k: global_state[k].cpu() + tampered_delta[k] for k in local_state}

        # Simulated SecAgg (no confidentiality, see SimulatedSecAgg). Masks cancel
        # only in the unweighted sum, so the update is scaled by n_i before
        # masking and the aggregator divides the masked sum by N.
        if self._secagg is not None:
            all_indices = list(range(self.num_clients))
            local_state = self._secagg.mask_update(
                local_state, self._client_idx, all_indices, scale=float(len(self.dataset))
            )

        # GAT: collect evidence. The committed hash binds the state, the
        # evidence (GAT only) and the metadata validators use to derive weights.
        # A model without node evidence (FunctionGATv3) commits no evidence and
        # states that in the metadata instead; nothing is substituted.
        ev_status = model_evidence_status(model) if self.model_type == "gat" else None
        if ev_status is not None:
            evidence_summary = None
        elif self.model_type == "gat":
            evidence_summary = self._collect_evidence_summary(model, loader)
            evidence_path = os.path.join(
                self.artifact_dir, f"round{round_:03d}_{self.client_id}_evidence.json"
            )
            with open(evidence_path, "w") as _f:
                json.dump(evidence_summary, _f)
        else:
            evidence_summary = None
        metadata = {
            "client_id": self.client_id,
            "round": round_,
            "num_samples": len(self.dataset),
        }
        if ev_status is not None:
            metadata["evidence_status"] = ev_status
        update_hash = hash_update_commitment(local_state, evidence_summary, metadata)
        meta_path = os.path.join(
            self.artifact_dir, f"round{round_:03d}_{self.client_id}_meta.json"
        )
        with open(meta_path, "w") as _f:
            json.dump(metadata, _f)

        artifact_path = os.path.join(
            self.artifact_dir, f"round{round_:03d}_{self.client_id}.pt"
        )
        torch.save(local_state, artifact_path)

        changed = [k for k in local_state
                   if not torch.equal(local_state[k], global_state[k].detach().cpu())]
        delta_sq = sum(float(((local_state[k].double() - global_state[k].detach().cpu().double())
                              ** 2).sum()) for k in local_state)
        self.round_log.append({
            "round": round_, "optimizer_steps": self._steps, "examples_seen": self._examples,
            "epochs_started": epochs_started, "max_steps_per_round": self.max_steps_per_round,
            "num_samples_committed": len(self.dataset),
            "tensors_changed": len(changed), "tensors_total": len(local_state),
            "delta_l2": delta_sq ** 0.5,
            "batch_exposure": {st: sum(1 for r in self.exposure_log if r["status"] == st)
                               for st in EXPOSURE_STATUSES},
        })

        return ClientUpdate(
            client_id=self.client_id,
            round=round_,
            state_dict=local_state,
            update_hash=update_hash,
            num_samples=len(self.dataset),
            evidence_summary=evidence_summary,
            evidence_status=ev_status,
        )

    def commit_to_chain(self, update: ClientUpdate, chain: MockPureChain) -> float:
        return chain.submit_update(update.round, update.client_id, update.update_hash)

    # ---- internals --------------------------------------------------------

    def _budget_exhausted(self) -> bool:
        return self.max_steps_per_round is not None and self._steps >= self.max_steps_per_round

    def _expose(self, status: str, labels: torch.Tensor | None, function_ids=None,
                dataset_indices=None, batch_size: int | None = None,
                error: BaseException | None = None) -> None:
        """Append one batch-exposure record (see EXPOSURE_SCHEMA in this module).

        labels are the dataset labels of the batch as drawn (before any
        label-flip attack). local_step is the completed-step count after this
        batch for "completed" and the count before it otherwise.
        """
        ys = [int(v) for v in labels.detach().cpu().reshape(-1).tolist()] if labels is not None else None
        fids = list(function_ids) if function_ids is not None else None
        rec = {
            "schema": EXPOSURE_SCHEMA,
            "client_id": self.client_id, "round": self._exposure_round,
            "epoch": self._exposure_epoch, "status": status,
            "local_step": self._steps,
            "batch_size": int(batch_size if batch_size is not None
                              else (len(ys) if ys is not None else 0)),
            "function_ids": fids,
            "model_input_sha256": ([self._model_input_by_fid.get(f) for f in fids]
                                   if fids is not None and self._model_input_by_fid else None),
            "dataset_indices": [int(i) for i in dataset_indices] if dataset_indices is not None else None,
            "labels": ys,
            "class_counts": ({str(c): ys.count(c) for c in sorted(set(ys))} if ys is not None else None),
            "label_flip_applied": bool(self.is_malicious and self.attack_type == "label_flip"
                                       and status in {"completed", "failed"}),
        }
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:500]
        self.exposure_log.append(rec)

    def _record_loss(self, loss: float, batch_size: int) -> None:
        """One record per completed step: the loss that step optimised."""
        self.batch_losses.append({"round": self._exposure_round, "local_step": self._steps,
                                  "batch_size": int(batch_size), "loss": float(loss)})

    def _count_step(self, n_examples: int) -> None:
        self._steps += 1
        self._examples += int(n_examples)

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
            has_bn = any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())
            for batch in loader:
                fids = getattr(batch, "function_id", None)
                if fids is not None and not isinstance(fids, (list, tuple)):
                    fids = [fids]
                if self._budget_exhausted():
                    self._expose("discarded_budget_exhausted", batch.y, fids,
                                 batch_size=batch.num_graphs)
                    break
                # Graph-level BatchNorm (FunctionGAT's MLP) cannot normalise a
                # single graph in training mode. A shuffled epoch ends with a
                # one-graph batch whenever n_i % batch_size == 1; it is skipped
                # and counted rather than crashing the round.
                if has_bn and batch.num_graphs < 2:
                    self.skipped_singleton_batches += 1
                    self._expose("skipped_singleton", batch.y, fids, batch_size=batch.num_graphs)
                    continue
                true_y = batch.y
                try:
                    batch = batch.to(self.device)
                    labels = batch.y
                    if self.is_malicious and self.attack_type == "label_flip":
                        labels = (labels + 1) % 4
                    optimizer.zero_grad()
                    logits, _ = graph_forward(model, batch)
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
                    loss_value = float(loss.detach())
                except Exception as exc:
                    self._expose("failed", true_y, fids, batch_size=batch.num_graphs, error=exc)
                    raise
                self._count_step(batch.num_graphs)
                self._expose("completed", true_y, fids, batch_size=batch.num_graphs)
                self._record_loss(loss_value, batch.num_graphs)
        else:
            # The token loader yields no example identifiers; function_ids
            # stay None rather than being reconstructed.
            for input_ids, attention_mask, labels in loader:
                if self._budget_exhausted():
                    self._expose("discarded_budget_exhausted", labels)
                    break
                true_y = labels
                try:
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
                    loss_value = float(loss.detach())
                except Exception as exc:
                    self._expose("failed", true_y, error=exc)
                    raise
                self._count_step(input_ids.size(0))
                self._expose("completed", true_y)
                self._record_loss(loss_value, input_ids.size(0))

    def _train_one_epoch_dpsgd(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        global_params: dict | None = None,
    ) -> None:
        """Per-example DP-SGD: round(1/q) Poisson-sampled steps at rate q = B / n."""
        n = len(self.dataset)
        q = min(1.0, self.batch_size / n)
        # reduction="sum": with a single example the default mean reduction
        # divides by that example's class weight, cancelling the weighting.
        criterion = nn.CrossEntropyLoss(
            weight=self.class_weights.to(self.device)
            if self.class_weights is not None else None,
            reduction="sum",
        )
        for _ in range(max(1, round(1.0 / q))):
            if self._budget_exhausted():
                break
            idx = dp_mod.poisson_sample_indices(n, q)
            examples = [self.dataset[int(i)] for i in idx]
            ex_fids = [getattr(ex, "function_id", None) for ex in examples] \
                if self.model_type == "gat" else None
            if ex_fids is not None and any(f is None for f in ex_fids):
                ex_fids = None
            ex_y = self._example_labels(examples)
            try:
                optimizer.zero_grad()
                dp_mod.dp_sgd_grads(
                    model,
                    examples,
                    lambda m, ex: self._example_loss(m, ex, criterion),
                    clip_norm=self.dp_clip_norm,
                    noise_multiplier=self.dp_noise_sigma,
                    expected_batch_size=q * n,
                )
                if global_params is not None:
                    # The proximal term does not depend on data, so adding its
                    # gradient after the noise is post-processing.
                    self._fedprox_penalty(model, global_params).backward()
                optimizer.step()
            except Exception as exc:
                self._expose("failed", ex_y, ex_fids, dataset_indices=idx,
                             batch_size=len(examples), error=exc)
                raise
            self._count_step(len(examples))
            self._expose("completed", ex_y, ex_fids, dataset_indices=idx, batch_size=len(examples))

    def _example_labels(self, examples) -> torch.Tensor | None:
        """Labels of already-drawn examples (no data access beyond them)."""
        if not examples:
            return torch.zeros(0, dtype=torch.long)
        try:
            if self.model_type == "gat":
                return torch.cat([ex.y.reshape(-1) for ex in examples])
            return torch.stack([torch.as_tensor(ex[-1]).reshape(()) for ex in examples])
        except Exception:
            return None

    def _example_loss(self, model: nn.Module, example, criterion: nn.Module) -> torch.Tensor:
        if self.model_type == "gat":
            from torch_geometric.data import Batch
            batch = Batch.from_data_list([example]).to(self.device)
            logits, _ = graph_forward(model, batch)
            labels = batch.y
        else:
            input_ids, attention_mask, label = example
            logits = model(
                input_ids.unsqueeze(0).to(self.device),
                attention_mask.unsqueeze(0).to(self.device),
            )
            labels = label.view(1).to(self.device)
        if self.is_malicious and self.attack_type == "label_flip":
            labels = (labels + 1) % 4
        return criterion(logits, labels)

    def _collect_evidence_summary(self, model: nn.Module, loader) -> dict:
        """Aggregate top-attention nodes from local data for the evidence commitment."""
        if not node_evidence_available(model):
            raise ValueError(f"{type(model).__name__} has no node evidence to summarise")
        model.eval()
        node_freq: Counter = Counter()
        node_score_sum: dict[int, float] = {}
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                _, evidence = graph_forward(model, batch)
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
