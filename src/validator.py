"""Validator committee.

Each validator independently:
  1. Reads the on-chain ModelRegistry entry for the round (weights + hashes).
  2. Loads each client's update artifact from off-chain storage.
  3. Verifies that each artifact's recomputed hash matches the per-client
     hash committed earlier in the UpdateRegistry.
  4. Recomputes the weighted aggregation locally.
  5. Hashes the recomputed model and compares to the aggregator's posted
     global_model_hash.
  6. Submits OK or REJECT to the on-chain VerificationLog.

In a real PoA² deployment validators would be distinct nodes signing blocks;
here they are independent processes-of-thought sharing the same in-process
mock chain. The protocol is identical.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch

from .hashing import hash_evidence, hash_gat_update, hash_state_dict
from .mock_chain import MockPureChain


@dataclass
class ValidatorVerdict:
    validator_id: str
    round: int
    verdict: str           # "OK" | "REJECT"
    reason: str
    recomputed_hash: str
    reported_hash: str


class Validator:
    def __init__(self, validator_id: str, artifact_dir: str):
        self.validator_id = validator_id
        self.artifact_dir = artifact_dir

    def verify_round(self, round_: int, chain: MockPureChain) -> ValidatorVerdict:
        global_entry = chain.get_global(round_)
        if global_entry is None:
            return self._reject(round_, "no_global_entry", "", "")

        update_entries = {u.client_id: u.update_hash for u in chain.get_updates_for_round(round_)}
        if not update_entries:
            return self._reject(round_, "no_client_updates", "", global_entry.global_model_hash)

        # Per-client artifact hash check.
        client_states: dict[str, dict[str, torch.Tensor]] = {}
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
            # GAT mode: client committed hash_gat_update(state, evidence).
            # Detect by presence of the evidence sidecar JSON.
            ev_path = os.path.join(
                self.artifact_dir, f"round{round_:03d}_{client_id}_evidence.json"
            )
            if os.path.exists(ev_path):
                with open(ev_path) as _f:
                    ev = json.load(_f)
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

        # Recompute weighted aggregation using the on-chain weights.
        weights = global_entry.weights
        if abs(sum(weights.values()) - 1.0) > 1e-4:
            return self._reject(
                round_, "weights_do_not_sum_to_one", "", global_entry.global_model_hash
            )
        if set(weights.keys()) != set(client_states.keys()):
            return self._reject(
                round_, "weight_client_set_mismatch", "", global_entry.global_model_hash
            )

        first = next(iter(client_states.values()))
        accum: dict[str, torch.Tensor] = {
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
            )
        else:
            verdict = ValidatorVerdict(
                validator_id=self.validator_id,
                round=round_,
                verdict="REJECT",
                reason="global_hash_mismatch",
                recomputed_hash=recomputed_hash,
                reported_hash=global_entry.global_model_hash,
            )
        return verdict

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
