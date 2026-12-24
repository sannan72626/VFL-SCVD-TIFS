"""FunctionGATv3: relation-typed FunctionGAT for the fgat-v3 graphs (Phase 2D).

Kept separate from src/gat_model.py so the historical FunctionGAT (BatchNorm,
untyped edges, 41-dim inputs) and its checkpoints stay reproducible.

Architecture:
  Linear(F -> H) + Norm + ELU
  4 x [ sum_r GATConv_r(H -> H, heads, concat) over edges of relation r
        + Linear_root(H -> H) ] + Norm + ELU + residual skip
  JK-concat [h1..h4] -> 4H; global mean + max pool -> 8H
  MLP: 8H -> 2H -> H -> num_classes (Norm + Dropout)

Each relation (AST, CFG next/true/false/back, data dependence, call receiver,
call value, and their reverses) has its own attention and projection, so edge
types change the computation rather than being stored and ignored. Norm is
"groupnorm" (per node / per graph embedding, batch-independent), "layernorm",
or "batchnorm". Checkpoints embed identity() and refuse to load into a model
whose identity differs, including the historical FunctionGAT.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_max_pool, global_mean_pool

ARCHITECTURE = "FunctionGATv3"
ARCHITECTURE_VERSION = "2"     # 1 had per-relation biases (batch-dependent); never checkpointed
NORMS = ("groupnorm", "batchnorm", "layernorm")


def make_norm(kind: str, channels: int, groups: int) -> nn.Module:
    if kind == "groupnorm":
        return nn.GroupNorm(groups, channels)
    if kind == "batchnorm":
        return nn.BatchNorm1d(channels)
    if kind == "layernorm":
        return nn.LayerNorm(channels)
    raise ValueError(f"norm must be one of {NORMS}, got {kind!r}")


class RelationalGATLayer(nn.Module):
    """Sum of per-relation GAT messages plus a root (self) transform.

    Relation convolutions have no bias: a GATConv bias reaches every node, so a
    node without in-edges of relation r would depend on whether r occurs
    elsewhere in the batch. The root Linear carries the only bias.
    """

    def __init__(self, channels: int, num_relations: int, heads: int, dropout: float):
        super().__init__()
        self.convs = nn.ModuleList([
            GATConv(channels, channels // heads, heads=heads, concat=True, dropout=dropout,
                    add_self_loops=False, bias=False)
            for _ in range(num_relations)
        ])
        self.root = nn.Linear(channels, channels)

    def forward(self, h, edge_index, edge_type):
        out = self.root(h)
        for r, conv in enumerate(self.convs):
            mask = edge_type == r
            if bool(mask.any()):
                out = out + conv(h, edge_index[:, mask])
        return out


class FunctionGATv3(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        num_relations: int,
        num_classes: int = 4,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.2,
        num_layers: int = 4,
        norm: str = "groupnorm",
        norm_groups: int = 8,
        representation: str = "fgat-v3.0",
    ):
        super().__init__()
        if hidden_dim % num_heads or hidden_dim % norm_groups:
            raise ValueError("hidden_dim must be divisible by num_heads and norm_groups")
        self.config = {
            "architecture": ARCHITECTURE, "architecture_version": ARCHITECTURE_VERSION,
            "representation": representation, "node_feature_dim": node_feature_dim,
            "num_relations": num_relations, "num_classes": num_classes,
            "hidden_dim": hidden_dim, "num_heads": num_heads, "dropout": dropout,
            "num_layers": num_layers, "norm": norm,
            "norm_groups": norm_groups if norm == "groupnorm" else None,
        }
        self.dropout = dropout
        H = hidden_dim

        def norm_(c):
            return make_norm(norm, c, norm_groups)

        self.input_proj = nn.Linear(node_feature_dim, H)
        self.norm0 = norm_(H)
        self.layers = nn.ModuleList([
            RelationalGATLayer(H, num_relations, num_heads, dropout) for _ in range(num_layers)])
        self.norms = nn.ModuleList([norm_(H) for _ in range(num_layers)])
        readout_dim = num_layers * H * 2
        self.mlp = nn.Sequential(
            nn.Linear(readout_dim, 2 * H), norm_(2 * H), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(2 * H, H), norm_(H), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(H, num_classes),
        )

    def forward(self, x, edge_index, edge_type, batch) -> tuple[torch.Tensor, dict]:
        if edge_type is None or edge_type.shape != edge_index.shape[1:]:
            raise ValueError("edge_type must give one relation id per edge")
        if edge_type.numel() and (int(edge_type.min()) < 0
                                  or int(edge_type.max()) >= self.config["num_relations"]):
            raise ValueError(f"edge_type outside 0..{self.config['num_relations'] - 1}; "
                             "edges of an unknown relation would be dropped silently")
        h = F.dropout(F.elu(self.norm0(self.input_proj(x))), p=self.dropout, training=self.training)
        layer_outs = []
        for layer, norm in zip(self.layers, self.norms):
            h_new = F.elu(norm(layer(h, edge_index, edge_type)))
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            h = h_new + h
            layer_outs.append(h)
        h_jk = torch.cat(layer_outs, dim=1)
        g = torch.cat([global_mean_pool(h_jk, batch), global_max_pool(h_jk, batch)], dim=1)
        return self.mlp(g), {}

    def identity(self) -> dict:
        blob = json.dumps(self.config, sort_keys=True).encode()
        return {**self.config, "identity_sha256": hashlib.sha256(blob).hexdigest()}


def save_checkpoint(model: FunctionGATv3, path: Path, extra: dict | None = None) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; refusing to overwrite")
    torch.save({"identity": model.identity(), "state_dict": model.state_dict(),
                "extra": extra or {}}, path)


def load_checkpoint(model: FunctionGATv3, path: Path) -> dict:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "identity" not in ckpt:
        raise ValueError(f"{path}: no FunctionGATv3 identity (historical or foreign checkpoint)")
    want, got = model.identity(), ckpt["identity"]
    if want["identity_sha256"] != got.get("identity_sha256"):
        diff = {k: (got.get(k), want.get(k)) for k in want if got.get(k) != want.get(k)}
        raise ValueError(f"{path}: checkpoint identity differs from model: {diff}")
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return ckpt.get("extra", {})
