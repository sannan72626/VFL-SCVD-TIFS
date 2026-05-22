"""Evidence-Aware Graph Attention Networks for SCVD.

Two architectures:

EvidenceAwareGAT (original, 2-layer):
  Linear(node_feature_dim → hidden_dim)
  GATConv(hidden_dim → hidden_dim, heads=4, concat=True)  → hidden_dim*4
  GATConv(hidden_dim*4 → hidden_dim, heads=4, concat=False)  → hidden_dim
  global_mean_pool  → hidden_dim
  Linear(hidden_dim → num_classes)

DeepEvidenceGAT (enhanced, 3-layer with residuals and BN):
  Linear(node_feature_dim → hidden_dim) + BN + ELU
  GATConv(hidden_dim, hidden_dim/heads, heads, concat=True) → hidden_dim
    + BatchNorm + ELU + residual skip
  GATConv(hidden_dim, hidden_dim/heads, heads, concat=True) → hidden_dim
    + BatchNorm + ELU + residual skip
  GATConv(hidden_dim, hidden_dim, heads, concat=False) → hidden_dim [evidence layer]
    + BatchNorm + ELU + residual skip
  cat(global_mean_pool, global_max_pool) → 2*hidden_dim
  MLP(2*hidden_dim → hidden_dim → num_classes) with BN + Dropout

forward() returns (logits [B, C], evidence dict) for both architectures.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool


class EvidenceAwareGAT(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        num_classes: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
        top_k: int = 5,
    ):
        super().__init__()
        self.top_k = top_k
        self.dropout = dropout

        self.input_proj = nn.Linear(node_feature_dim, hidden_dim)

        self.conv1 = GATConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            heads=num_heads,
            concat=True,
            dropout=dropout,
        )
        # conv1 output: hidden_dim * num_heads
        self.conv2 = GATConv(
            in_channels=hidden_dim * num_heads,
            out_channels=hidden_dim,
            heads=num_heads,
            concat=False,
            dropout=dropout,
        )

        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        Args:
            x:          [total_nodes, node_feature_dim]
            edge_index: [2, total_edges]
            batch:      [total_nodes] graph membership indices

        Returns:
            logits:   [batch_size, num_classes]
            evidence: {"top_node_ids": list[int], "scores": list[float]}
        """
        x = F.dropout(F.elu(self.input_proj(x)), p=self.dropout, training=self.training)

        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 2: capture attention weights for evidence
        x, (ei_out, alpha) = self.conv2(x, edge_index, return_attention_weights=True)
        # alpha: [num_edges, num_heads]

        evidence = self._extract_evidence(ei_out, alpha, x.size(0))

        x = global_mean_pool(x, batch)
        logits = self.head(x)
        return logits, evidence

    # ------------------------------------------------------------------
    # Evidence extraction
    # ------------------------------------------------------------------

    def _extract_evidence(
        self,
        edge_index: torch.Tensor,
        alpha: torch.Tensor,
        num_nodes: int,
    ) -> dict:
        """Rank nodes by mean attention weight received across all heads."""
        src = edge_index[0]           # which node is being attended *to*
        alpha_mean = alpha.mean(dim=1)  # [num_edges] — mean across heads

        node_scores = torch.zeros(num_nodes, device=alpha.device)
        count = torch.zeros(num_nodes, device=alpha.device)
        node_scores.scatter_add_(0, src, alpha_mean)
        count.scatter_add_(0, src, torch.ones_like(alpha_mean))
        node_scores = node_scores / count.clamp(min=1.0)

        k = min(self.top_k, num_nodes)
        values, indices = torch.topk(node_scores, k=k)

        return {
            "top_node_ids": indices.detach().cpu().tolist(),
            "scores": values.detach().cpu().tolist(),
        }


# ------------------------------------------------------------------
# DeepEvidenceGAT: 3-layer with residuals, BatchNorm, mean+max pooling
# ------------------------------------------------------------------

class DeepEvidenceGAT(nn.Module):
    """Enhanced 3-layer GAT with residual connections and dual pooling.

    Each GAT layer is followed by BatchNorm + ELU + residual skip.
    The readout concatenates global mean and global max pools for richer
    graph-level representations. The final MLP has two hidden layers.

    Attention weights from layer 3 are used for evidence extraction (same
    API as EvidenceAwareGAT so the FL loop is fully compatible).
    """

    def __init__(
        self,
        node_feature_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.3,
        top_k: int = 5,
    ):
        super().__init__()
        self.top_k = top_k
        self.dropout = dropout

        head_dim = hidden_dim // num_heads  # channels per head (concat=True → hidden_dim)

        self.input_proj = nn.Linear(node_feature_dim, hidden_dim)
        self.bn0 = nn.BatchNorm1d(hidden_dim)

        self.conv1 = GATConv(hidden_dim, head_dim, heads=num_heads, concat=True, dropout=dropout)
        self.bn1 = nn.BatchNorm1d(hidden_dim)

        self.conv2 = GATConv(hidden_dim, head_dim, heads=num_heads, concat=True, dropout=dropout)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        # Evidence layer — concat=False so output dim = hidden_dim (not hidden_dim*heads)
        self.conv3 = GATConv(hidden_dim, hidden_dim, heads=num_heads, concat=False, dropout=dropout)
        self.bn3 = nn.BatchNorm1d(hidden_dim)

        # Dual-pool readout: mean + max → 2*hidden_dim
        readout_dim = 2 * hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        # Input projection
        h = F.elu(self.bn0(self.input_proj(x)))
        h = F.dropout(h, p=self.dropout, training=self.training)

        # Layer 1 + residual
        h1 = F.elu(self.bn1(self.conv1(h, edge_index)))
        h1 = F.dropout(h1, p=self.dropout, training=self.training)
        h1 = h1 + h  # residual skip

        # Layer 2 + residual
        h2 = F.elu(self.bn2(self.conv2(h1, edge_index)))
        h2 = F.dropout(h2, p=self.dropout, training=self.training)
        h2 = h2 + h1  # residual skip

        # Layer 3 (evidence layer) + residual
        h3, (ei_out, alpha) = self.conv3(h2, edge_index, return_attention_weights=True)
        h3 = F.elu(self.bn3(h3))
        h3 = h3 + h2  # residual skip

        evidence = self._extract_evidence(ei_out, alpha, h3.size(0))

        # Dual-pool readout
        g_mean = global_mean_pool(h3, batch)
        g_max  = global_max_pool(h3, batch)
        g = torch.cat([g_mean, g_max], dim=1)

        logits = self.mlp(g)
        return logits, evidence

    def _extract_evidence(
        self,
        edge_index: torch.Tensor,
        alpha: torch.Tensor,
        num_nodes: int,
    ) -> dict:
        src = edge_index[0]
        alpha_mean = alpha.mean(dim=1)
        node_scores = torch.zeros(num_nodes, device=alpha.device)
        count = torch.zeros(num_nodes, device=alpha.device)
        node_scores.scatter_add_(0, src, alpha_mean)
        count.scatter_add_(0, src, torch.ones_like(alpha_mean))
        node_scores = node_scores / count.clamp(min=1.0)
        k = min(self.top_k, num_nodes)
        values, indices = torch.topk(node_scores, k=k)
        return {
            "top_node_ids": indices.detach().cpu().tolist(),
            "scores": values.detach().cpu().tolist(),
        }


# ------------------------------------------------------------------
# FunctionGAT: 4-layer JK-Net for small function-level AST graphs
# ------------------------------------------------------------------

class FunctionGAT(nn.Module):
    """4-layer GAT with JumpingKnowledge (concat) for function-level graphs.

    Designed for small AST graphs (avg 15-20 nodes, 41-dim features).

    Architecture:
      Linear(node_feature_dim → H) + BN + ELU
      4 × [GATConv(H → H, heads, concat) + BN + ELU + residual skip]
      JK-concat: [h0, h1, h2, h3] → 4H
      global_mean_pool + global_max_pool → 8H
      MLP: 8H → 2H → H → num_classes  (BN + Dropout each layer)

    JumpingKnowledge ensures that both local (layer-1) and long-range
    (layer-4) structural features contribute to the graph embedding —
    critical for tiny graphs where deep layers may aggregate over the
    whole graph.
    """

    def __init__(
        self,
        node_feature_dim: int = 41,
        num_classes: int = 4,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.2,
        top_k: int = 5,
    ):
        super().__init__()
        self.top_k   = top_k
        self.dropout = dropout
        H            = hidden_dim
        head_dim     = H // num_heads  # per-head output dim; concat → H total

        self.input_proj = nn.Linear(node_feature_dim, H)
        self.bn0        = nn.BatchNorm1d(H)

        self.convs = nn.ModuleList([
            GATConv(H, head_dim, heads=num_heads, concat=True, dropout=dropout)
            for _ in range(4)
        ])
        self.bns = nn.ModuleList([nn.BatchNorm1d(H) for _ in range(4)])

        # JK-concat: 4 layers × H each → 4H; dual pool → 8H
        readout_dim = 4 * H * 2
        self.mlp = nn.Sequential(
            nn.Linear(readout_dim, 2 * H),
            nn.BatchNorm1d(2 * H),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * H, H),
            nn.BatchNorm1d(H),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(H, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        h = F.dropout(F.elu(self.bn0(self.input_proj(x))), p=self.dropout, training=self.training)

        layer_outs = []
        ei_last, alpha_last = None, None
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            if i < 3:
                h_new = F.elu(bn(conv(h, edge_index)))
            else:
                # capture attention on final layer for evidence
                h_new, (ei_last, alpha_last) = conv(h, edge_index, return_attention_weights=True)
                h_new = F.elu(bn(h_new))
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            h_new = h_new + h  # residual skip
            layer_outs.append(h_new)
            h = h_new

        # JK-concat: concatenate all layer outputs per node
        h_jk = torch.cat(layer_outs, dim=1)  # [nodes, 4H]

        # Dual pooling
        g_mean = global_mean_pool(h_jk, batch)   # [B, 4H]
        g_max  = global_max_pool(h_jk, batch)    # [B, 4H]
        g      = torch.cat([g_mean, g_max], dim=1)  # [B, 8H]

        logits = self.mlp(g)

        evidence = {}
        if ei_last is not None:
            evidence = self._extract_evidence(ei_last, alpha_last, h.size(0))

        return logits, evidence

    def _extract_evidence(self, edge_index, alpha, num_nodes):
        src        = edge_index[0]
        alpha_mean = alpha.mean(dim=1)
        scores     = torch.zeros(num_nodes, device=alpha.device)
        count      = torch.zeros(num_nodes, device=alpha.device)
        scores.scatter_add_(0, src, alpha_mean)
        count.scatter_add_(0, src, torch.ones_like(alpha_mean))
        scores = scores / count.clamp(min=1.0)
        k = min(self.top_k, num_nodes)
        vals, idx = torch.topk(scores, k=k)
        return {"top_node_ids": idx.detach().cpu().tolist(),
                "scores": vals.detach().cpu().tolist()}


# ------------------------------------------------------------------
# Config factory
# ------------------------------------------------------------------

def build_gat_from_config(cfg: dict) -> EvidenceAwareGAT:
    arch = cfg["model"].get("architecture", "gat")
    if arch == "function_gat":
        return FunctionGAT(
            node_feature_dim=cfg["model"]["node_feature_dim"],
            num_classes=cfg["dataset"]["num_classes"],
            hidden_dim=cfg["model"].get("hidden_dim", 256),
            num_heads=cfg["model"].get("num_heads", 8),
            dropout=cfg["model"].get("dropout", 0.3),
        )
    if arch == "deep_gat":
        return DeepEvidenceGAT(
            node_feature_dim=cfg["model"]["node_feature_dim"],
            num_classes=cfg["dataset"]["num_classes"],
            hidden_dim=cfg["model"].get("hidden_dim", 256),
            num_heads=cfg["model"].get("num_heads", 8),
            dropout=cfg["model"].get("dropout", 0.3),
            top_k=cfg["model"].get("top_k_evidence", 5),
        )
    return EvidenceAwareGAT(
        node_feature_dim=cfg["model"]["node_feature_dim"],
        num_classes=cfg["dataset"]["num_classes"],
        hidden_dim=cfg["model"].get("hidden_dim", 128),
        num_heads=cfg["model"].get("num_heads", 4),
        dropout=cfg["model"].get("dropout", 0.1),
        top_k=cfg["model"].get("top_k_evidence", 5),
    )


# ------------------------------------------------------------------
# Smoke test
# ------------------------------------------------------------------

if __name__ == "__main__":
    import torch
    from torch_geometric.data import Data, Batch

    torch.manual_seed(42)
    data_list = []
    for _ in range(3):
        num_nodes = 10
        x = torch.randn(num_nodes, 33)
        # Random valid edges (no self-loops)
        src = torch.randint(0, num_nodes, (20,))
        dst = torch.randint(0, num_nodes, (20,))
        edge_index = torch.stack([src, dst])
        data_list.append(Data(x=x, edge_index=edge_index, y=torch.tensor([0])))

    batch = Batch.from_data_list(data_list)

    model = EvidenceAwareGAT(node_feature_dim=33, num_classes=4)
    model.eval()
    with torch.no_grad():
        logits, evidence = model(batch.x, batch.edge_index, batch.batch)

    print(f"logits shape : {logits.shape}")
    print(f"evidence keys: {list(evidence.keys())}")
    print(f"top_node_ids : {evidence['top_node_ids']}")
    print(f"scores       : {[round(s, 4) for s in evidence['scores']]}")
    assert logits.shape == (3, 4), f"expected (3,4) got {logits.shape}"
    assert len(evidence["top_node_ids"]) == 5
    assert len(evidence["scores"]) == 5
    print("\nAll assertions passed.")
