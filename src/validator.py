"""Validator committee.

Each validator independently:
  1. Reads the on-chain ModelRegistry entry for the round (weights + hashes).
  2. Loads each client's update artifact from off-chain storage.
  3. Verifies that each artifact's recomputed hash matches the per-client
     hash committed earlier in the UpdateRegistry.
  4. Derives the aggregation weights itself (n_i / N from the committed
     client metadata for FedAvg, a recomputed selection for Multi-Krum) and
     rejects the round if the posted weights differ.
  5. Recomputes the aggregation with the derived weights, hashes it and
     compares the hash to the aggregator's posted global_model_hash.
  6. Submits OK or REJECT to the on-chain VerificationLog.

Commitments made by current clients bind state, evidence and metadata
(client_id, round, num_samples) via hash_update_commitment. Artifacts from
earlier runs have no metadata sidecar; for those the validator falls back to
the legacy hash and to the aggregator's posted weights, and reports
weights_source="aggregator_supplied". The historical FLTrust rule is always
checked with the posted weights because validators hold no root data.

All validators run in the same process and read the same ledger (the mock
chain, or the adapter's in-process mirror for PureChain/Ethereum/Sepolia);
every transaction is signed by one key. They are not independent nodes.

Evidence policy (v3 guard repair). The constructor takes a required
evidence_policy (src/evidence_policy.py) fixed by the caller from the run
configuration and model class. Under V3_EVIDENCE_POLICY every client's
committed metadata must carry exactly EVIDENCE_UNAVAILABLE_V3, no evidence
file may exist and the posted evidence_hash must be empty; metadata is
required and require_metadata=False is refused. Under
HISTORICAL_EVIDENCE_POLICY no client may declare an evidence_status.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch

from .hashing import (
    hash_evidence,
    hash_gat_update,
    hash_state_dict,
    hash_update_commitment,
)
from .evidence_policy import (
    client_declaration_problem,
    meta_status,
    require_policy,
    round_evidence_hash_problem,
)
from .mock_chain import MockPureChain

# Rules for which validators derive the weights themselves.
FEDAVG_RULES = {"weighted_fedavg", "secagg_prescaled_fedavg"}
KRUM_RULE = "multi_krum"
WEIGHT_ATOL = 1e-12


@dataclass
class ValidatorVerdict:
    validator_id: str
    round: int
    verdict: str           # "OK" | "REJECT"
    reason: str
    recomputed_hash: str
    reported_hash: str
    weights_source: str = "aggregator_supplied"   # or "derived"


class Validator:
    def __init__(
        self,
        validator_id: str,
        artifact_dir: str,
        krum_f: int = 1,
        krum_m: int | None = None,
        require_metadata: bool | None = None,
        *,
        evidence_policy,
    ):
        self.validator_id = validator_id
        self.artifact_dir = artifact_dir
        self.krum_f = krum_f
        self.krum_m = krum_m
        self.evidence_policy = require_policy(evidence_policy)
        if self.evidence_policy.metadata_required:
            if require_metadata is False:
                raise ValueError(f"evidence policy {self.evidence_policy.name!r} requires "
                                 "committed metadata; require_metadata=False is refused")
            require_metadata = True
        self.require_metadata = bool(require_metadata)

    def verify_round(self, round_: int, chain: MockPureChain) -> ValidatorVerdict:
        global_entry = chain.get_global(round_)
        if global_entry is None:
            return self._reject(round_, "no_global_entry", "", "")

        posted_updates = chain.get_updates_for_round(round_)
        update_entries = {u.client_id: u.update_hash for u in posted_updates}
        if not update_entries:
            return self._reject(round_, "no_client_updates", "", global_entry.global_model_hash)
        if len(update_entries) != len(posted_updates):
            # A second commitment from the same client would otherwise
            # silently replace the first.
            dup = sorted({u.client_id for u in posted_updates
                          if sum(v.client_id == u.client_id for v in posted_updates) > 1})
            return self._reject(
                round_, f"duplicate_client_update:{','.join(dup)}", "",
                global_entry.global_model_hash,
            )

        # Per-client artifact hash check.
        client_states: dict[str, dict[str, torch.Tensor]] = {}
        metas: dict[str, dict] = {}
        for client_id, posted_update_hash in update_entries.items():
            artifact_path = os.path.join(
                self.artifact_dir, f"round{round_:03d}_{client_id}.pt"
            )
            if not os.path.exists(artifact_path):
                return self._reject(
                    round_,
                    f"missing_artifact:{client_id}",
                    "",
                    global_entry.global_model_hash,
                )
            state = torch.load(artifact_path, map_location="cpu", weights_only=True)
            ev_path = os.path.join(
                self.artifact_dir, f"round{round_:03d}_{client_id}_evidence.json"
            )
            ev = None
            if os.path.exists(ev_path):
                with open(ev_path) as _f:
                    ev = json.load(_f)
            meta_path = os.path.join(
                self.artifact_dir, f"round{round_:03d}_{client_id}_meta.json"
            )
            if os.path.exists(meta_path):
                with open(meta_path) as _f:
                    meta = json.load(_f)
                if meta.get("client_id") != client_id or meta.get("round") != round_:
                    return self._reject(
                        round_,
                        f"metadata_mismatch:{client_id}",
                        "",
                        global_entry.global_model_hash,
                    )
                metas[client_id] = meta
                # The trusted policy, not the other clients, says what this
                # client must declare (an evidence file declared absent is
                # one of the violations).
                problem = client_declaration_problem(
                    self.evidence_policy, client_id, meta_status(meta), ev is not None)
                if problem is not None:
                    return self._reject(round_, problem, "", global_entry.global_model_hash)
                recomputed_update_hash = hash_update_commitment(state, ev, meta)
            elif self.require_metadata:
                return self._reject(
                    round_,
                    f"missing_metadata:{client_id}",
                    "",
                    global_entry.global_model_hash,
                )
            elif ev is not None:
                # Legacy GAT commitment: hash_gat_update(state, evidence).
                recomputed_update_hash = hash_gat_update(state, ev)
            else:
                recomputed_update_hash = hash_state_dict(state)
            if recomputed_update_hash != posted_update_hash:
                return self._reject(
                    round_,
                    f"client_hash_mismatch:{client_id}",
                    "",
                    global_entry.global_model_hash,
                )
            client_states[client_id] = state

        # Declared absence of evidence: every client was checked against the
        # policy above (metadata is required under the v3 policy, so no client
        # escapes the check); the posted evidence_hash must then be empty.
        problem = round_evidence_hash_problem(self.evidence_policy, global_entry.evidence_hash)
        if problem is not None:
            return self._reject(round_, problem, "", global_entry.global_model_hash)

        posted = global_entry.weights
        rule = global_entry.aggregation_rule
        if set(posted.keys()) != set(client_states.keys()):
            return self._reject(
                round_, "weight_client_set_mismatch", "", global_entry.global_model_hash
            )
        if abs(sum(posted.values()) - 1.0) > 1e-4:
            return self._reject(
                round_, "weights_do_not_sum_to_one", "", global_entry.global_model_hash
            )

        derived = self._derive_weights(rule, client_states, metas)
        if derived is None:
            if rule == "secagg_prescaled_fedavg":
                # Without committed n_i the prescaled sum cannot be normalised.
                return self._reject(
                    round_, "missing_metadata_for_secagg", "",
                    global_entry.global_model_hash,
                )
            weights = posted
            weights_source = "aggregator_supplied"
        else:
            if any(abs(derived[c] - posted[c]) > WEIGHT_ATOL for c in derived):
                return self._reject(
                    round_, "weights_mismatch", "", global_entry.global_model_hash
                )
            weights = derived
            weights_source = "derived"

        if rule == "secagg_prescaled_fedavg":
            from .secure_aggregation import aggregate_prescaled
            total = sum(int(metas[c]["num_samples"]) for c in client_states)
            accum = aggregate_prescaled(list(client_states.values()), total)
        else:
            first = next(iter(client_states.values()))
            accum = {
                k: torch.zeros_like(v, dtype=torch.float32) for k, v in first.items()
            }
            for client_id, state in client_states.items():
                w = weights[client_id]
                for k in accum:
                    accum[k] = accum[k] + state[k].to(torch.float32) * w

        recomputed_hash = hash_state_dict(accum)

        # Evidence verification — only active in GAT mode (evidence_hash non-empty).
        if global_entry.evidence_hash:
            node_score_sum: dict[int, float] = {}
            node_count: dict[int, int] = {}
            for client_id in weights:
                ev_path = os.path.join(
                    self.artifact_dir,
                    f"round{round_:03d}_{client_id}_evidence.json",
                )
                if not os.path.exists(ev_path):
                    return self._reject(
                        round_,
                        f"missing_evidence:{client_id}",
                        recomputed_hash,
                        global_entry.global_model_hash,
                    )
                with open(ev_path) as _f:
                    ev = json.load(_f)
                for nid, sc in zip(ev["top_node_ids"], ev["scores"]):
                    node_score_sum[nid] = node_score_sum.get(nid, 0.0) + sc
                    node_count[nid] = node_count.get(nid, 0) + 1
            if node_count:
                top5 = sorted(node_count, key=lambda n: -node_count[n])[:5]
                recomputed_ev = {
                    "top_node_ids": top5,
                    "scores": [
                        round(node_score_sum[n] / node_count[n], 6) for n in top5
                    ],
                }
                if hash_evidence(recomputed_ev) != global_entry.evidence_hash:
                    return self._reject(
                        round_,
                        "evidence_hash_mismatch",
                        recomputed_hash,
                        global_entry.global_model_hash,
                    )

        if recomputed_hash == global_entry.global_model_hash:
            verdict = ValidatorVerdict(
                validator_id=self.validator_id,
                round=round_,
                verdict="OK",
                reason="hash_match",
                recomputed_hash=recomputed_hash,
                reported_hash=global_entry.global_model_hash,
                weights_source=weights_source,
            )
        else:
            verdict = ValidatorVerdict(
                validator_id=self.validator_id,
                round=round_,
                verdict="REJECT",
                reason="global_hash_mismatch",
                recomputed_hash=recomputed_hash,
                reported_hash=global_entry.global_model_hash,
                weights_source=weights_source,
            )
        return verdict

    def _derive_weights(
        self,
        rule: str,
        client_states: dict[str, dict[str, torch.Tensor]],
        metas: dict[str, dict],
    ) -> dict[str, float] | None:
        """Weights the validator establishes itself, or None if it cannot.

        Client order is the ledger's submission order, which is also the
        order the aggregator received the updates in.
        """
        if rule in FEDAVG_RULES:
            if set(metas) != set(client_states):
                return None
            total = sum(int(metas[c]["num_samples"]) for c in client_states)
            return {c: int(metas[c]["num_samples"]) / total for c in client_states}
        if rule == KRUM_RULE:
            from .trust_aggregator import multi_krum_weights
            ids = list(client_states.keys())
            weights, _ = multi_krum_weights(
                [client_states[c] for c in ids], ids, self.krum_f, self.krum_m
            )
            return weights
        return None

    def commit_verdict(self, verdict: ValidatorVerdict, chain: MockPureChain) -> float:
        return chain.submit_verdict(
            round_=verdict.round,
            validator_id=verdict.validator_id,
            verdict=verdict.verdict,
            recomputed_hash=verdict.recomputed_hash,
            reported_hash=verdict.reported_hash,
        )

    def _reject(
        self, round_: int, reason: str, recomputed: str, reported: str
    ) -> ValidatorVerdict:
        return ValidatorVerdict(
            validator_id=self.validator_id,
            round=round_,
            verdict="REJECT",
            reason=reason,
            recomputed_hash=recomputed,
            reported_hash=reported,
        )
