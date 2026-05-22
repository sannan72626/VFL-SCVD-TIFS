"""Graph dataset and federated split utilities for GAT-based SCVD.

Loads from data/graph_manifest.json + per-graph .pt files produced by
data/build_graph_dataset.py.

Usage:
    client_datasets, test_dataset = build_graph_federated_datasets(
        num_clients=5, split="iid"
    )
    loader = make_graph_loader(client_datasets[0], batch_size=16)
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).parent.parent
MANIFEST_FILE         = ROOT / "data" / "graph_manifest.json"
MANIFEST_SLITHER_FILE = ROOT / "data" / "function_manifest_slither.json"


# ------------------------------------------------------------------
# Dataset class
# ------------------------------------------------------------------

class SmartBugsGraphDataset(Dataset):
    """Graph dataset over pre-built PyG .pt files.

    Args:
        entries:  list of manifest dicts (keys: path, label, parse_ok, ...)
        preload:  if True, load all graphs into RAM at init time to avoid
                  repeated disk I/O during training (recommended for <5k graphs)
    """

    def __init__(self, entries: list[dict], preload: bool = False):
        self.entries = entries
        self._cache: list | None = None
        if preload:
            self._cache = [
                self._load(i) for i in range(len(entries))
            ]

    def _load(self, idx: int):
        e = self.entries[idx]
        data = torch.load(e["path"], weights_only=False)
        # Always override y with the manifest label (handles relabeled manifests)
        data.y = torch.tensor([e["label"]], dtype=torch.long)
        return data

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        if self._cache is not None:
            return self._cache[idx]
        return self._load(idx)

    # PyG Dataset interface aliases (used by some PyG internals)
    def len(self) -> int:
        return len(self.entries)

    def get(self, idx: int):
        return self[idx]


# ------------------------------------------------------------------
# Federated split
# ------------------------------------------------------------------

def build_graph_federated_datasets(
    num_clients: int,
    split: str = "iid",
    seed: int = 42,
    alpha: float = 0.1,
) -> tuple[list[SmartBugsGraphDataset], SmartBugsGraphDataset]:
    """Load manifest and split into per-client train + global test datasets.

    Args:
        num_clients: number of FL clients
        split:       "iid" | "non_iid"
        seed:        random seed for reproducibility
        alpha:       Dirichlet concentration (non_iid only; smaller = more skewed)

    Returns:
        (list[SmartBugsGraphDataset], SmartBugsGraphDataset)
        per-client train datasets and a global test dataset
    """
    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_FILE}\n"
            "Run data/build_graph_dataset.py first."
        )

    with open(MANIFEST_FILE) as f:
        all_entries: list[dict] = json.load(f)

    # Only use successfully parsed entries
    entries = [e for e in all_entries if e["parse_ok"]]
    if not entries:
        raise ValueError("No parse_ok=True entries found in manifest.")

    rng = np.random.default_rng(seed)
    random.seed(seed)

    # Shuffle
    idx_perm = rng.permutation(len(entries)).tolist()
    entries = [entries[i] for i in idx_perm]

    # 80/20 train/test split
    n_test = max(1, int(0.2 * len(entries)))
    test_entries = entries[:n_test]
    train_entries = entries[n_test:]

    test_dataset = SmartBugsGraphDataset(test_entries)

    if split == "iid":
        client_datasets = _iid_split(train_entries, num_clients)
    elif split == "non_iid":
        client_datasets = _non_iid_split(train_entries, num_clients, alpha, rng)
    else:
        raise ValueError(f"Unknown split mode: {split!r}")

    return client_datasets, test_dataset


def build_function_graph_federated_datasets(
    num_clients: int,
    split: str = "iid",
    seed: int = 42,
    alpha: float = 0.5,
) -> tuple[list["SmartBugsGraphDataset"], "SmartBugsGraphDataset"]:
    """Load function_manifest_slither.json and split into per-client train + global test.

    Uses 15% test split (matching centralized FunctionGAT training ratio).
    Returns (client_datasets, test_dataset) — same interface as build_graph_federated_datasets.
    """
    if not MANIFEST_SLITHER_FILE.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_SLITHER_FILE}\n"
            "Run data/build_slither_manifest.py first."
        )

    with open(MANIFEST_SLITHER_FILE) as f:
        all_entries: list[dict] = [e for e in json.load(f) if e.get("parse_ok", True)]

    rng = np.random.default_rng(seed)
    idx_perm = rng.permutation(len(all_entries)).tolist()
    entries = [all_entries[i] for i in idx_perm]

    n_test = max(1, int(0.15 * len(entries)))
    test_entries = entries[:n_test]
    train_entries = entries[n_test:]

    test_dataset = SmartBugsGraphDataset(test_entries)

    if split == "iid":
        client_datasets = _iid_split(train_entries, num_clients)
    elif split == "non_iid":
        client_datasets = _non_iid_split(train_entries, num_clients, alpha, rng)
    else:
        raise ValueError(f"Unknown split mode: {split!r}")

    return client_datasets, test_dataset


def _iid_split(
    entries: list[dict], num_clients: int
) -> list[SmartBugsGraphDataset]:
    per_client = len(entries) // num_clients
    datasets: list[SmartBugsGraphDataset] = []
    for i in range(num_clients):
        start = i * per_client
        end = (i + 1) * per_client if i < num_clients - 1 else len(entries)
        datasets.append(SmartBugsGraphDataset(entries[start:end]))
    return datasets


def _non_iid_split(
    entries: list[dict],
    num_clients: int,
    alpha: float,
    rng: np.random.Generator,
) -> list[SmartBugsGraphDataset]:
    """Dirichlet(alpha) split — small alpha = highly skewed per client."""
    by_class: dict[int, list[dict]] = defaultdict(list)
    for e in entries:
        by_class[e["label"]].append(e)

    client_buckets: list[list[dict]] = [[] for _ in range(num_clients)]

    for cls_entries in by_class.values():
        rng.shuffle(cls_entries)
        proportions = rng.dirichlet([alpha] * num_clients)
        counts = (proportions / proportions.sum() * len(cls_entries)).astype(int)
        # Fix rounding: give remainder to last client
        counts[-1] = len(cls_entries) - counts[:-1].sum()
        counts = np.maximum(counts, 0)
        idx = 0
        for client_i, count in enumerate(counts):
            client_buckets[client_i].extend(cls_entries[idx: idx + int(count)])
            idx += int(count)

    # Guarantee every client has at least 1 sample
    for i, bucket in enumerate(client_buckets):
        if len(bucket) == 0:
            client_buckets[i] = [entries[i % len(entries)]]

    return [SmartBugsGraphDataset(b) for b in client_buckets]


# ------------------------------------------------------------------
# DataLoader factory
# ------------------------------------------------------------------

def make_graph_loader(
    dataset: SmartBugsGraphDataset,
    batch_size: int,
    shuffle: bool = True,
):
    """Return a torch_geometric DataLoader over the graph dataset."""
    from torch_geometric.loader import DataLoader
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
    )


# ------------------------------------------------------------------
# Smoke test
# ------------------------------------------------------------------

if __name__ == "__main__":
    print("Building federated graph datasets (IID, 5 clients) ...")
    client_ds, test_ds = build_graph_federated_datasets(
        num_clients=5, split="iid", seed=42
    )
    print(f"Test dataset:    {len(test_ds)} graphs")
    for i, ds in enumerate(client_ds):
        print(f"  Client {i}:      {len(ds)} graphs")

    print("\nSample batch from client 0:")
    loader = make_graph_loader(client_ds[0], batch_size=4, shuffle=False)
    batch = next(iter(loader))
    print(f"  batch.x shape:          {batch.x.shape}")
    print(f"  batch.edge_index shape: {batch.edge_index.shape}")
    print(f"  batch.y:                {batch.y}")
    print(f"  batch.batch:            {batch.batch[:12]}...")

    print("\nNon-IID split (5 clients, alpha=0.1) ...")
    client_ds_noniid, _ = build_graph_federated_datasets(
        num_clients=5, split="non_iid", seed=42
    )
    for i, ds in enumerate(client_ds_noniid):
        from collections import Counter
        labels = Counter(ds.entries[j]["label"] for j in range(len(ds)))
        print(f"  Client {i}: {len(ds)} graphs  labels={dict(labels)}")

    print("\nAll checks passed.")
