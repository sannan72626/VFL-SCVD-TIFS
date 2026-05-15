"""Synthetic Solidity-token dataset for the FL-SCVD simulation.

Each sample is a tokenized contract snippet of fixed length. Four labels are
generated with characteristic token co-occurrence patterns so the classifier
can actually learn signal:

  0  clean                 - normal arithmetic, transfer, require pattern
  1  reentrancy            - call.value followed by state-write
  2  integer_overflow      - unchecked add/mul on user-supplied uint
  3  timestamp_dependence  - block.timestamp used in branch / require

Token IDs are integers in [0, vocab_size). A small dictionary of "named"
tokens is reserved at the top of the vocab so each pattern is recognizable
when you print the sequence. Padding is token 0.

To swap in a real dataset (SmartBugs-Wild, ESC), implement a Dataset
subclass with the same (input_ids, attention_mask, label) signature.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# Reserved named tokens (kept stable across runs for interpretability)
NAMED_TOKENS = {
    "PAD":              0,
    "FUNCTION":         1,
    "REQUIRE":          2,
    "RETURN":           3,
    "CALL_VALUE":       4,   # signature of reentrancy
    "STATE_WRITE":      5,   # signature of reentrancy when after CALL_VALUE
    "UNCHECKED_ADD":    6,   # signature of integer overflow
    "UNCHECKED_MUL":    7,
    "BLOCK_TIMESTAMP":  8,   # signature of timestamp dependence
    "BRANCH":           9,
    "TRANSFER":        10,
    "ASSIGN":          11,
    "UINT_VAR":        12,
    "ADDR_VAR":        13,
    "MAPPING_GET":     14,
    "MAPPING_SET":     15,
    "MODIFIER":        16,
    "EVENT_EMIT":      17,
    "SAFE_ADD":        18,
    "SAFE_MUL":        19,
}

# Everything from this id upward is "noise vocabulary" — generic identifiers,
# operators, and literals that contribute background variation.
NOISE_START = 32


def _emit_clean(rng: np.random.Generator, length: int) -> list[int]:
    """Normal-looking contract logic with safe math and require checks."""
    seq: list[int] = []
    while len(seq) < length:
        choice = rng.choice(
            [
                NAMED_TOKENS["FUNCTION"],
                NAMED_TOKENS["REQUIRE"],
                NAMED_TOKENS["SAFE_ADD"],
                NAMED_TOKENS["SAFE_MUL"],
                NAMED_TOKENS["MAPPING_GET"],
                NAMED_TOKENS["MAPPING_SET"],
                NAMED_TOKENS["TRANSFER"],
                NAMED_TOKENS["EVENT_EMIT"],
            ]
        )
        seq.append(int(choice))
        # interleave with 0–3 noise tokens
        for _ in range(int(rng.integers(0, 4))):
            seq.append(int(rng.integers(NOISE_START, 256)))
    return seq[:length]


def _emit_reentrancy(rng: np.random.Generator, length: int) -> list[int]:
    """call.value() followed by a state write — classic reentrancy signature."""
    seq = _emit_clean(rng, length)
    # Inject the bad pattern at a random position with enough room
    start = int(rng.integers(0, max(1, length - 6)))
    seq[start] = NAMED_TOKENS["CALL_VALUE"]
    seq[start + 1] = int(rng.integers(NOISE_START, 256))
    seq[start + 2] = int(rng.integers(NOISE_START, 256))
    seq[start + 3] = NAMED_TOKENS["STATE_WRITE"]
    seq[start + 4] = NAMED_TOKENS["MAPPING_SET"]
    return seq[:length]


def _emit_integer_overflow(rng: np.random.Generator, length: int) -> list[int]:
    """Unchecked add/mul on a uint variable — overflow signature."""
    seq = _emit_clean(rng, length)
    start = int(rng.integers(0, max(1, length - 5)))
    op = NAMED_TOKENS["UNCHECKED_ADD"] if rng.random() < 0.5 else NAMED_TOKENS["UNCHECKED_MUL"]
    seq[start] = NAMED_TOKENS["UINT_VAR"]
    seq[start + 1] = op
    seq[start + 2] = NAMED_TOKENS["UINT_VAR"]
    seq[start + 3] = NAMED_TOKENS["ASSIGN"]
    return seq[:length]


def _emit_timestamp(rng: np.random.Generator, length: int) -> list[int]:
    """block.timestamp consumed in a branch — timestamp dependence."""
    seq = _emit_clean(rng, length)
    start = int(rng.integers(0, max(1, length - 4)))
    seq[start] = NAMED_TOKENS["BLOCK_TIMESTAMP"]
    seq[start + 1] = NAMED_TOKENS["BRANCH"]
    seq[start + 2] = int(rng.integers(NOISE_START, 256))
    return seq[:length]


_EMITTERS = [_emit_clean, _emit_reentrancy, _emit_integer_overflow, _emit_timestamp]


class SolidityTokenDataset(Dataset):
    """In-memory tokenized synthetic dataset.

    Each item is (input_ids, attention_mask, label). All sequences are
    pre-padded to `max_seq_len`; attention_mask is 1 for non-pad positions.
    """

    def __init__(self, samples: list[tuple[list[int], int]], max_seq_len: int):
        self.samples = samples
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens, label = self.samples[idx]
        ids = torch.zeros(self.max_seq_len, dtype=torch.long)
        mask = torch.zeros(self.max_seq_len, dtype=torch.long)
        n = min(len(tokens), self.max_seq_len)
        ids[:n] = torch.tensor(tokens[:n], dtype=torch.long)
        mask[:n] = 1
        return ids, mask, torch.tensor(label, dtype=torch.long)


def _generate_samples(
    n: int, max_seq_len: int, seed: int, label_distribution: np.ndarray | None = None
) -> list[tuple[list[int], int]]:
    """Generate `n` (sequence, label) pairs."""
    rng = np.random.default_rng(seed)
    out: list[tuple[list[int], int]] = []
    if label_distribution is None:
        label_distribution = np.array([0.4, 0.2, 0.2, 0.2])
    label_distribution = label_distribution / label_distribution.sum()
    for _ in range(n):
        label = int(rng.choice(4, p=label_distribution))
        seq = _EMITTERS[label](rng, max_seq_len)
        out.append((seq, label))
    return out


def build_federated_datasets(
    num_clients: int,
    samples_per_client: int,
    test_samples: int,
    max_seq_len: int,
    split: str = "iid",
    seed: int = 42,
) -> tuple[list[SolidityTokenDataset], SolidityTokenDataset]:
    """Return (per-client train datasets, global test dataset).

    iid     — every client sees the natural label distribution.
    non_iid — each client over-represents a different vulnerability class
              (Dirichlet-style heterogeneity, simulated by skewing the prior).
    """
    rng = np.random.default_rng(seed)
    client_datasets: list[SolidityTokenDataset] = []

    if split == "iid":
        for i in range(num_clients):
            samples = _generate_samples(
                samples_per_client, max_seq_len, seed=seed + 100 + i
            )
            client_datasets.append(SolidityTokenDataset(samples, max_seq_len))

    elif split == "non_iid":
        # Each client over-represents one class (mod num_classes), with the
        # rest of the distribution kept thin but non-zero.
        for i in range(num_clients):
            dominant = i % 4
            dist = np.full(4, 0.05, dtype=float)
            dist[dominant] = 0.85
            dist[0] += max(0.0, 1.0 - dist.sum())  # keep mass on 1.0
            dist = dist / dist.sum()
            samples = _generate_samples(
                samples_per_client,
                max_seq_len,
                seed=seed + 100 + i,
                label_distribution=dist,
            )
            client_datasets.append(SolidityTokenDataset(samples, max_seq_len))
    else:
        raise ValueError(f"Unknown split mode: {split}")

    # Test set is always IID across all four classes.
    test_samples_list = _generate_samples(test_samples, max_seq_len, seed=seed + 999)
    test_dataset = SolidityTokenDataset(test_samples_list, max_seq_len)

    # Touch rng so it is referenced (kept for future deterministic shuffling)
    _ = rng.integers(0, 1)
    return client_datasets, test_dataset


def make_loader(
    dataset: SolidityTokenDataset, batch_size: int, shuffle: bool = True
) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


# ---------------------------------------------------------------------------
# SmartBugs real-contract dataset
# ---------------------------------------------------------------------------

_SMARTBUGS_DATA_FILE = Path(__file__).parent.parent / "data" / "smartbugs_dataset.json"
_smartbugs_cache: dict | None = None


def _load_smartbugs_data() -> dict:
    global _smartbugs_cache
    if _smartbugs_cache is None:
        with open(_SMARTBUGS_DATA_FILE) as f:
            _smartbugs_cache = json.load(f)
    return _smartbugs_cache


class SmartBugsDataset(Dataset):
    """Dataset over real SmartBugs contracts (pre-tokenized in smartbugs_dataset.json)."""

    def __init__(self, samples: list[dict]):
        self.samples = samples
        self.max_seq_len = len(samples[0]["input_ids"]) if samples else 128

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        item = self.samples[idx]
        ids = torch.tensor(item["input_ids"], dtype=torch.long)
        mask = (ids != 0).long()
        label = torch.tensor(item["label"], dtype=torch.long)
        return ids, mask, label


def build_federated_datasets_smartbugs(
    num_clients: int,
    split: str = "iid",
    seed: int = 42,
) -> tuple[list[SmartBugsDataset], SmartBugsDataset]:
    """Return (per-client train datasets, global test dataset) from SmartBugs contracts."""
    data = _load_smartbugs_data()
    samples: list[dict] = data["samples"]

    rng = np.random.default_rng(seed)
    n = len(samples)
    perm = rng.permutation(n)
    n_test = max(1, int(0.2 * n))
    test_samples = [samples[int(i)] for i in perm[:n_test]]
    train_samples = [samples[int(i)] for i in perm[n_test:]]

    test_dataset = SmartBugsDataset(test_samples)

    if split == "iid":
        rng.shuffle(train_samples)
        per_client = len(train_samples) // num_clients
        client_datasets: list[SmartBugsDataset] = []
        for i in range(num_clients):
            start = i * per_client
            end = (i + 1) * per_client if i < num_clients - 1 else len(train_samples)
            client_datasets.append(SmartBugsDataset(train_samples[start:end]))

    elif split == "non_iid":
        # Dirichlet(alpha=0.1) allocation per class
        alpha = 0.1
        by_class: dict[int, list[dict]] = {c: [] for c in range(4)}
        for s in train_samples:
            by_class[s["label"]].append(s)

        client_buckets: list[list[dict]] = [[] for _ in range(num_clients)]
        for cls_samples in by_class.values():
            rng.shuffle(cls_samples)
            proportions = rng.dirichlet([alpha] * num_clients)
            proportions = (proportions / proportions.sum() * len(cls_samples)).astype(int)
            # Fix rounding to use all samples
            proportions[-1] = len(cls_samples) - proportions[:-1].sum()
            proportions = np.maximum(proportions, 0)
            idx = 0
            for client_i, count in enumerate(proportions):
                client_buckets[client_i].extend(cls_samples[idx: idx + count])
                idx += count

        # Guarantee each client has at least 1 sample (Dirichlet can assign 0 for rare classes)
        for i, bucket in enumerate(client_buckets):
            if len(bucket) == 0:
                client_buckets[i] = [train_samples[i % len(train_samples)]]

        client_datasets = [SmartBugsDataset(b) for b in client_buckets]

    else:
        raise ValueError(f"Unknown split mode: {split!r}")

    return client_datasets, test_dataset
