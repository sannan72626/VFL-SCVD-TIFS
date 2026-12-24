"""Client smoke test (transformer path, no PyG): DP-SGD step + commitment sidecar."""

from __future__ import annotations

import json
import os
import tempfile

import pytest
import torch
import torch.nn as nn

from src.client import FederatedClient
from src.data import SolidityTokenDataset
from src.hashing import hash_update_commitment


class TinyTokenModel(nn.Module):
    def __init__(self, norm: nn.Module | None = None):
        super().__init__()
        self.emb = nn.Embedding(32, 8)
        self.norm = norm if norm is not None else nn.LayerNorm(8)
        self.head = nn.Linear(8, 4)

    def forward(self, input_ids, attention_mask):
        h = (self.emb(input_ids) * attention_mask.unsqueeze(-1)).mean(dim=1)
        return self.head(self.norm(h))


def _dataset(n=20):
    g = torch.Generator().manual_seed(0)
    samples = [(torch.randint(1, 32, (6,), generator=g).tolist(), i % 4) for i in range(n)]
    return SolidityTokenDataset(samples, max_seq_len=8)


def _client(tmp, **kw):
    return FederatedClient(
        client_id="client_00", dataset=_dataset(), local_epochs=1, batch_size=5,
        learning_rate=1e-2, device=torch.device("cpu"), artifact_dir=tmp, **kw,
    )


def test_dpsgd_round_writes_meta_bound_commitment():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        client = _client(tmp, dp_enabled=True, dp_clip_norm=1.0, dp_noise_sigma=1.0,
                         dp_mechanism="dpsgd_per_example")
        model = TinyTokenModel()
        global_state = {k: v.clone() for k, v in model.state_dict().items()}
        update = client.train_one_round(global_state, model, round_=1)
        with open(os.path.join(tmp, "round001_client_00_meta.json")) as f:
            meta = json.load(f)
        assert meta == {"client_id": "client_00", "round": 1, "num_samples": 20}
        saved = torch.load(os.path.join(tmp, "round001_client_00.pt"), weights_only=True)
        assert update.update_hash == hash_update_commitment(saved, None, meta)
        assert not torch.equal(saved["head.weight"], global_state["head.weight"])


def test_dpsgd_refuses_batchnorm_models():
    with tempfile.TemporaryDirectory() as tmp:
        client = _client(tmp, dp_enabled=True, dp_mechanism="dpsgd_per_example")
        model = TinyTokenModel(norm=nn.BatchNorm1d(8))
        with pytest.raises(ValueError, match="BatchNorm"):
            client.train_one_round(model.state_dict(), model, round_=1)
