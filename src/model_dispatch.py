"""One forward interface for the graph models used by the FL loop.

The historical graph models (EvidenceAwareGAT, DeepEvidenceGAT, FunctionGAT)
take (x, edge_index, batch) and return (logits, node-attribution evidence).
FunctionGATv3 takes (x, edge_index, edge_type, batch) and returns
(logits, {}): it has no node-attribution output.

graph_forward() picks the call from the model class, never by trying one
signature and falling back to the other, and refuses the two silent
mismatches:
  * a v3 model given a batch without edge_type (relations would be lost);
  * a historical model given a batch that carries edge_type (its relation
    identifiers would be ignored).

node_evidence_available() says whether a model produces node-attribution
evidence. Callers that commit to evidence must record its absence
explicitly (EVIDENCE_UNAVAILABLE_V3) instead of substituting placeholder
node ids or scores.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .gat_model_v3 import FunctionGATv3

MODEL_KEY_V3 = "function_gat_v3"
LOADER_V3 = "function_graph_manifest_v3"
EVIDENCE_UNAVAILABLE_V3 = "unavailable:FunctionGATv3_no_node_attribution"


class GraphInterfaceError(ValueError):
    """A graph batch does not match the input interface of the model."""


def is_v3(model: nn.Module) -> bool:
    return isinstance(model, FunctionGATv3)


def node_evidence_available(model: nn.Module) -> bool:
    return not is_v3(model)


def evidence_status(model: nn.Module) -> str | None:
    """None for models with node evidence (historical semantics), else the status."""
    return None if node_evidence_available(model) else EVIDENCE_UNAVAILABLE_V3


def graph_forward(model: nn.Module, batch: Any) -> tuple[torch.Tensor, dict | None]:
    """Return (logits, evidence). evidence is None when the model has none."""
    edge_type = getattr(batch, "edge_type", None)
    if is_v3(model):
        if edge_type is None:
            raise GraphInterfaceError(
                "FunctionGATv3 needs batch.edge_type; this batch has no relation ids")
        logits, extra = model(batch.x, batch.edge_index, edge_type, batch.batch)
        if extra:
            raise GraphInterfaceError(
                f"FunctionGATv3 returned unexpected evidence keys {sorted(extra)}")
        return logits, None
    if edge_type is not None:
        raise GraphInterfaceError(
            f"{type(model).__name__} takes untyped edges; the batch carries edge_type, "
            "which it would ignore")
    logits, evidence = model(batch.x, batch.edge_index, batch.batch)
    return logits, evidence
