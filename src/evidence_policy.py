"""Trusted evidence policy for aggregation and validation.

The policy says what every client in a round must declare about
node-attribution evidence. It is fixed by whoever constructs the aggregator
or validator, from the validated run configuration and the model class,
never from what the clients send:

  * HISTORICAL_EVIDENCE_POLICY: historical models. No client may declare an
    evidence_status; evidence files and the posted evidence_hash follow the
    historical rules unchanged.
  * V3_EVIDENCE_POLICY: FunctionGATv3, which has no node attribution. Every
    client must declare exactly EVIDENCE_UNAVAILABLE_V3 (a str, present, not
    None, not empty, no other value), must not carry an evidence file or
    summary, and the posted evidence_hash must be empty. Committed metadata
    is required.

A v3 round whose clients all omit the field is therefore rejected under the
v3 policy; nothing is inferred from the omission. The policy does not change
what is hashed: commitments, serializers and the historical golden hashes are
untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .model_dispatch import EVIDENCE_UNAVAILABLE_V3, is_v3

POLICY_HISTORICAL = "historical"
POLICY_V3 = "function_gat_v3"


class EvidencePolicyError(ValueError):
    """The policy cannot be established, or is inconsistent with the model/config."""


@dataclass(frozen=True)
class EvidencePolicy:
    name: str
    # None: no client may declare a status (historical). A str: every client
    # must declare exactly this status and carry no evidence.
    required_status: str | None
    # Metadata sidecars are required under this policy whatever the caller says.
    metadata_required: bool

    def __post_init__(self) -> None:
        known = {(POLICY_HISTORICAL, None, False), (POLICY_V3, EVIDENCE_UNAVAILABLE_V3, True)}
        if (self.name, self.required_status, self.metadata_required) not in known:
            raise EvidencePolicyError(f"unknown evidence policy {self!r}")


HISTORICAL_EVIDENCE_POLICY = EvidencePolicy(POLICY_HISTORICAL, None, False)
V3_EVIDENCE_POLICY = EvidencePolicy(POLICY_V3, EVIDENCE_UNAVAILABLE_V3, True)


def require_policy(policy: Any) -> EvidencePolicy:
    """Refuse anything that is not one of the two policy constants."""
    if policy is not HISTORICAL_EVIDENCE_POLICY and policy is not V3_EVIDENCE_POLICY:
        raise EvidencePolicyError(
            "evidence_policy must be HISTORICAL_EVIDENCE_POLICY or V3_EVIDENCE_POLICY "
            f"(from src.evidence_policy), got {policy!r}")
    return policy


def policy_for_run(model: Any, v3_loader: bool) -> EvidencePolicy:
    """Policy from the validated config (v3 loader) and the model class; both must agree."""
    if bool(v3_loader) != is_v3(model):
        raise EvidencePolicyError(
            f"config says v3 loader={bool(v3_loader)} but the model is {type(model).__name__}")
    return V3_EVIDENCE_POLICY if is_v3(model) else HISTORICAL_EVIDENCE_POLICY


_MISSING = object()


def client_declaration_problem(policy: EvidencePolicy, client_id: str, status: Any = _MISSING,
                               has_evidence: bool = False) -> str | None:
    """Reason code for a client that violates the policy, or None.

    `status` is the client's evidence_status: omit the argument (or pass the
    module's _MISSING) when the key is absent from the metadata, so absence and
    an explicit None stay distinguishable. `has_evidence` is True when the
    client carries an evidence file or summary.
    """
    if policy.required_status is None:
        if status is not _MISSING:
            return f"evidence_status_unexpected:{client_id}"
        return None
    if status is _MISSING:
        return f"evidence_status_missing:{client_id}"
    if status is None:
        return f"evidence_status_null:{client_id}"
    if not isinstance(status, str):
        return f"evidence_status_not_str:{client_id}"
    if status == "":
        return f"evidence_status_empty:{client_id}"
    if status != policy.required_status:
        return f"evidence_status_wrong:{client_id}"
    if has_evidence:
        return f"evidence_present_but_declared_unavailable:{client_id}"
    return None


def meta_status(meta: dict) -> Any:
    """The metadata's evidence_status, or _MISSING when the key is absent."""
    return meta["evidence_status"] if "evidence_status" in meta else _MISSING


def round_evidence_hash_problem(policy: EvidencePolicy, posted_evidence_hash: Any) -> str | None:
    """Under the v3 policy the posted evidence_hash must be empty."""
    if policy.required_status is not None and posted_evidence_hash:
        return "evidence_hash_without_evidence"
    return None
