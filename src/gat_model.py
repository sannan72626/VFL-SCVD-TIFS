"""Evidence-Aware Graph Attention Network for SCVD.

Architecture per graph:
  Linear(node_feature_dim → hidden_dim)
  GATConv(hidden_dim → hidden_dim, heads=4, concat=True)  → hidden_dim*4
  GATConv(hidden_dim*4 → hidden_dim, heads=4, concat=False)  → hidden_dim
  global_mean_pool  → hidden_dim
  Linear(hidden_dim → num_classes)

forward() returns (logits [B, C], evidence dict).
Evidence = top-K node indices ranked by their mean in-attention across all
heads in layer 2 — these are the AST nodes the model most relied on.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATConv, global_mean_pool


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
# Config factory
# ------------------------------------------------------------------

def build_gat_from_config(cfg: dict) -> EvidenceAwareGAT:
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
