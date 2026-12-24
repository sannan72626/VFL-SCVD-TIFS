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
# Fixed split manifests (scripts/build_split_manifests.py)
# ------------------------------------------------------------------

class ManifestGraphDataset(SmartBugsGraphDataset):
    """Graphs listed in a fixed split manifest.

    Every graph is preloaded and its content hash (all tensors except y) is
    checked against the manifest, so a modified .pt file cannot enter a run
    unnoticed. The manifest label overrides the stored y, which differs for
    3,888 graphs (see data/splits/*/split_report.json).
    """

    def __init__(self, entries: list[dict], verify: bool = True):
        super().__init__([{**e, "path": str(ROOT / e["graph_id"])} for e in entries],
                         preload=True)
        if verify:
            from .splits import graph_content_hash
            for e, data in zip(self.entries, self._cache):
                if graph_content_hash(data) != e["content_sha256"]:
                    raise ValueError(f"{e['graph_id']}: content does not match the manifest")

    @property
    def graph_ids(self) -> list[str]:
        return [e["graph_id"] for e in self.entries]


def split_record(split_dir: str | Path) -> dict:
    """Verified hashes of the fixed manifests in split_dir (no graphs loaded)."""
    from .splits import load_split, manifest_hash
    split_dir = Path(split_dir)
    with open(split_dir / "train.json") as f:
        representation = json.load(f).get("representation")
    if representation == "fgat-v3.0":
        raise ValueError(f"{split_dir} holds fgat-v3.0 manifests; use dataset.loader="
                         "'function_graph_manifest_v3' with model.architecture='function_gat_v3'")
    manifests = {}
    for name in ("train", "val", "test", "client_train", "fltrust_root"):
        manifests[name] = manifest_hash(load_split(split_dir, name, verify=True))
    report = split_dir / "split_report.json"
    from .provenance import sha256_file
    # A split is confirmatory-eligible only if its report says so explicitly;
    # fgat_v1 predates the flag and stays ineligible (PHASE2B_DATA_AND_LEARNABILITY.md).
    readiness = (json.loads(report.read_text()).get("readiness")
                 if report.is_file() else None) or {}
    return {"split_dir": str(split_dir), "manifests": manifests,
            "split_report_sha256": sha256_file(report) if report.is_file() else None,
            "confirmatory_eligible": readiness.get("confirmatory_eligible") is True,
            "readiness_blockers": readiness.get("blockers", ["split report declares no readiness"])}


def _class_counts(entries: list[dict]) -> dict[int, int]:
    counts: dict[int, int] = defaultdict(int)
    for e in entries:
        counts[int(e["label"])] += 1
    return dict(sorted(counts.items()))


def _smoke_subset(entries: list[dict], subset: dict) -> tuple[list[dict], list[dict], dict]:
    """Small training pool and held-out selection set, both from `entries`.

    Whole families are held out for selection; held-out graphs whose content
    also occurs in the training pool are dropped (the same rule the split
    builder applies to validation).
    """
    rng = np.random.default_rng(subset["seed"])
    families = sorted({e["family_id"] for e in entries})
    held = {str(f) for f in rng.choice(families, size=subset.get("holdout_families", 2),
                                        replace=False)}
    pool = [e for e in entries if e["family_id"] not in held]
    train = [pool[i] for i in sorted(rng.choice(len(pool), size=min(len(pool),
                                                 subset["max_train_graphs"]), replace=False))]
    train_contents = {e["content_sha256"] for e in train}
    held_rows = [e for e in entries if e["family_id"] in held]
    kept = [e for e in held_rows if e["content_sha256"] not in train_contents]
    if len(kept) > subset.get("max_holdout_graphs", len(kept)):
        kept = [kept[i] for i in sorted(rng.choice(len(kept), size=subset["max_holdout_graphs"],
                                                   replace=False))]
    meta = {"holdout_families": sorted(held),
            "holdout_dropped_as_duplicate_of_train": len(held_rows) - len(
                [e for e in held_rows if e["content_sha256"] not in train_contents])}
    return train, kept, meta


def _partition(entries: list[dict], num_clients: int, split: str, rng: np.random.Generator,
               alpha: float, size_fractions: list[float] | None) -> list[list[dict]]:
    if split == "iid":
        entries = [entries[i] for i in rng.permutation(len(entries))]
        if size_fractions is None:
            return [list(ds.entries) for ds in _iid_split(entries, num_clients)]
        if len(size_fractions) != num_clients:
            raise ValueError("clients.size_fractions must have one entry per client")
        total = float(sum(size_fractions))
        cuts = np.round(np.cumsum(size_fractions) / total * len(entries)).astype(int)
        cuts[-1] = len(entries)
        starts = np.concatenate([[0], cuts[:-1]])
        parts = [entries[a:b] for a, b in zip(starts, cuts)]
        if any(len(p) == 0 for p in parts):
            raise ValueError("clients.size_fractions leaves a client without data")
        return parts
    if split == "non_iid":
        if size_fractions is not None:
            raise ValueError("clients.size_fractions applies to the iid split only")
        return [list(ds.entries) for ds in _non_iid_split(list(entries), num_clients, alpha, rng)]
    raise ValueError(f"Unknown split mode: {split!r}")


def build_manifest_federated_datasets(
    split_dir: str | Path,
    num_clients: int,
    split: str = "iid",
    partition_seed: int = 0,
    alpha: float = 0.5,
    size_fractions: list[float] | None = None,
    selection_split: str = "val",
    load_test: bool = True,
    subset: dict | None = None,
) -> dict:
    """Per-client training sets, a selection set and (optionally) the test set.

    Client data comes only from the client_train manifest (train minus the
    reserved FLTrust root pool). Only the client partition depends on
    partition_seed; the selection and test manifests are fixed by split_dir.
    With `subset` (smoke runs) the selection set is held out from
    client_train as well, and the val and test graphs are never loaded.
    """
    from .splits import load_split
    from .provenance import ids_sha256
    record = split_record(split_dir)
    pool = load_split(split_dir, "client_train")
    subset_meta = None
    if subset:
        pool, selection_entries, subset_meta = _smoke_subset(pool, subset)
        selection_split = "smoke_holdout_from_client_train"
        load_test = False
    else:
        if selection_split != "val":
            raise ValueError("selection_split must be 'val' outside smoke runs")
        selection_entries = load_split(split_dir, "val")

    rng = np.random.default_rng(partition_seed)
    parts = _partition(pool, num_clients, split, rng, alpha, size_fractions)
    clients = [ManifestGraphDataset(p) for p in parts]
    selection = ManifestGraphDataset(selection_entries)
    test = ManifestGraphDataset(load_split(split_dir, "test")) if load_test else None

    training_ids = [gid for ds in clients for gid in ds.graph_ids]
    info = {
        **record,
        "client_split": "client_train",
        "partition_seed": partition_seed,
        "partition": split,
        "size_fractions": size_fractions,
        "subset": subset,
        "subset_meta": subset_meta,
        "clients": [{"num_graphs": len(ds), "class_counts": _class_counts(ds.entries),
                     "graph_ids_sha256": ids_sha256(ds.graph_ids)} for ds in clients],
        "training_graph_ids_sha256": ids_sha256(training_ids),
        "selection_split": selection_split,
        "selection_num_graphs": len(selection),
        "selection_class_counts": _class_counts(selection.entries),
        "selection_graph_ids_sha256": ids_sha256(selection.graph_ids),
        "test_loaded": test is not None,
    }
    return {"clients": clients, "selection": selection, "test": test,
            "training_graph_ids": training_ids, "info": info}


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
