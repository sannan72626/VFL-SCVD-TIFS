"""Lightweight Transformer-encoder classifier for SCVD.

Small by design: 2 layers, 4 heads, 64-dim embeddings. The point of this
slice is the verifiability protocol, not architecture novelty.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class SCVDClassifier(nn.Module):
    """Token-embedding + small Transformer encoder + mean pool + linear head."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embedding_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        ffn_dim: int = 128,
        max_seq_len: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.pos_enc = PositionalEncoding(embedding_dim, max_len=max_seq_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(embedding_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        x = self.pos_enc(x)
        # `src_key_padding_mask` expects True where padding lives.
        pad_mask = attention_mask == 0
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        # Mean-pool over non-padding positions.
        mask_f = attention_mask.unsqueeze(-1).float()
        summed = (x * mask_f).sum(dim=1)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        pooled = summed / denom
        logits = self.head(pooled)
        return logits


class BiLSTMAttentionClassifier(nn.Module):
    """Bidirectional LSTM with dot-product attention pooling for SCVD."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embedding_dim: int = 128,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.emb_dropout = nn.Dropout(p=dropout)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        lstm_out_dim = hidden_size * 2  # bidirectional
        self.attn_proj = nn.Linear(lstm_out_dim, lstm_out_dim)
        self.attn_score = nn.Linear(lstm_out_dim, 1)
        self.out_dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(lstm_out_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.emb_dropout(self.embedding(input_ids))       # [B, L, E]
        lstm_out, _ = self.lstm(x)                            # [B, L, 2H]
        energy = torch.tanh(self.attn_proj(lstm_out))         # [B, L, 2H]
        scores = self.attn_score(energy)                      # [B, L, 1]
        pad_mask = (attention_mask == 0).unsqueeze(-1)        # [B, L, 1]
        scores = scores.masked_fill(pad_mask, -1e9)
        weights = torch.softmax(scores, dim=1)                # [B, L, 1]
        context = (weights * lstm_out).sum(dim=1)             # [B, 2H]
        logits = self.head(self.out_dropout(context))
        return logits


def build_model_from_config(cfg: dict) -> nn.Module:
    arch = cfg["model"].get("architecture", "transformer")

    if arch == "function_gat_v3":
        # Separate key: historical "function_gat" configs still build FunctionGAT.
        from src.fgat_v3_federated import build_function_gat_v3
        return build_function_gat_v3(cfg)

    if arch in {"gat", "deep_gat", "function_gat"}:
        from src.gat_model import build_gat_from_config
        return build_gat_from_config(cfg)

    vocab_size = cfg["dataset"].get("vocab_size_override", cfg["dataset"]["vocab_size"])

    if arch == "bilstm":
        return BiLSTMAttentionClassifier(
            vocab_size=vocab_size,
            num_classes=cfg["dataset"]["num_classes"],
            embedding_dim=cfg["model"]["embedding_dim"],
            hidden_size=cfg["model"]["hidden_size"],
            num_layers=cfg["model"]["num_layers"],
            dropout=cfg["model"]["dropout"],
        )

    # default: transformer
    return SCVDClassifier(
        vocab_size=vocab_size,
        num_classes=cfg["dataset"]["num_classes"],
        embedding_dim=cfg["model"]["embedding_dim"],
        num_layers=cfg["model"]["num_layers"],
        num_heads=cfg["model"]["num_heads"],
        ffn_dim=cfg["model"]["ffn_dim"],
        max_seq_len=cfg["dataset"]["max_seq_len"],
        dropout=cfg["model"]["dropout"],
    )
