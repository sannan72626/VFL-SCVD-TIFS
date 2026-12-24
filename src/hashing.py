"""SHA-256 commitments over model state dicts and aggregation metadata.

The verifiability protocol relies on every party hashing the same canonical
byte sequence and getting the same digest. Three rules to keep that true:

1. Sort state-dict keys alphabetically before serializing.
2. Cast every tensor to float32, contiguous, on CPU before taking bytes.
3. For metadata (round, weights), serialize as JSON with sort_keys=True.

If any of those drift, the validator and aggregator will disagree even when
they computed the same model — and that breaks the experiment.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import torch


def _canonical_state_bytes(state_dict: dict[str, torch.Tensor]) -> bytes:
    """Return the canonical byte representation of a model state dict."""
    parts: list[bytes] = []
    for name in sorted(state_dict.keys()):
        tensor = state_dict[name].detach().to(dtype=torch.float32, device="cpu").contiguous()
        # Include the parameter name so two same-shaped tensors don't collide.
        parts.append(name.encode("utf-8"))
        parts.append(b":")
        parts.append(bytes(tensor.numpy().tobytes()))
        parts.append(b"|")
    return b"".join(parts)


def hash_state_dict(state_dict: dict[str, torch.Tensor]) -> str:
    """Return the SHA-256 hex digest of a model state dict."""
    return hashlib.sha256(_canonical_state_bytes(state_dict)).hexdigest()


def hash_metadata(obj: dict[str, Any]) -> str:
    """SHA-256 over a JSON-serialized metadata object (sorted keys)."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_evidence(evidence: dict) -> str:
    """SHA-256 over the evidence dict from EvidenceAwareGAT.forward().

    evidence = {"top_node_ids": [int, ...], "scores": [float, ...]}

    The hash is computed over sorted (node_id, score) pairs so that
    two evidence dicts with the same nodes in different order produce
    the same hash.
    """
    pairs = sorted(
        zip(evidence["top_node_ids"], [round(s, 6) for s in evidence["scores"]])
    )
    payload = json.dumps(
        {"nodes": pairs},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hash_gat_update(state_dict: dict[str, torch.Tensor], evidence: dict) -> str:
    """Combined SHA-256 of model state dict + evidence summary.

    Used by FL clients to commit both the model update and the
    evidence (which AST nodes drove predictions) in a single hash.
    """
    model_h = hash_state_dict(state_dict)
    evid_h = hash_evidence(evidence)
    combined = (model_h + "|" + evid_h).encode("utf-8")
    return hashlib.sha256(combined).hexdigest()


def hash_update_commitment(
    state_dict: dict[str, torch.Tensor],
    evidence: dict | None,
    metadata: dict[str, Any],
) -> str:
    """SHA-256 binding a client update to its metadata.

    metadata = {"client_id": str, "round": int, "num_samples": int}

    Committing num_samples lets validators derive FedAvg weights themselves
    instead of trusting the weights the aggregator posts, and binding
    client_id and round prevents an artifact from being replayed under
    another client or round. evidence is None for non-GAT models.
    """
    model_h = hash_state_dict(state_dict)
    evid_h = hash_evidence(evidence) if evidence is not None else ""
    meta_h = hash_metadata(metadata)
    combined = (model_h + "|" + evid_h + "|" + meta_h).encode("utf-8")
    return hashlib.sha256(combined).hexdigest()
