"""Leakage-controlled data partitions for the function-graph dataset.

The historical loaders (graph_data.build_function_graph_federated_datasets and
scripts/train_function_gat.py) split graphs at random, so functions of the
same contract, the seven SolidiFI variants of one base contract, and
byte-identical graphs land on both sides of the train/test boundary, and the
test set changes with the training seed. This module builds fixed manifests
instead:

1. inventory      every graph -> function, source file, source hash, known
                  family (SolidiFI base contract N, or the SmartBugs file),
                  and two graph hashes (exact content; permutation-invariant
                  Weisfeiler-Lehman).
2. families       known families are merged when their normalised source
                  lines are near-clones (Jaccard >= CLONE_JACCARD).
3. split          whole families are assigned to train / val / test.
4. dedup policy   a val graph whose exact content occurs in train, or a test
                  graph whose content occurs in train or val, is excluded from
                  that evaluation split (reason recorded). Train is not
                  modified.

The node-feature matrix alone is never used as an identity: two graphs are
exact duplicates only if x, edge_index and edge_attr (every stored tensor
except the label) are byte-identical, and contract identity comes from the
.sol source bytes, not from graph features.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

ROOT = Path(__file__).parent.parent
SLITHER_MANIFEST = ROOT / "data" / "function_manifest_slither.json"
SMARTBUGS_ROOT = ROOT / "data" / "smartbugs_curated" / "dataset"
SOLIDIFI_ROOT = ROOT / "data" / "solidifi_repo" / "buggy_contracts"

LABEL_NAMES = {0: "clean", 1: "reentrancy", 2: "arithmetic", 3: "timestamp"}
CLONE_JACCARD = 0.70
WL_ITERATIONS = 3
SPLITS = ("train", "val", "test")


# ------------------------------------------------------------------
# Graph hashes
# ------------------------------------------------------------------

def graph_tensors(data: Any) -> dict[str, torch.Tensor]:
    """Every stored tensor attribute except the label y."""
    return {k: v for k, v in data.to_dict().items()
            if k != "y" and isinstance(v, torch.Tensor)}


def graph_content_hash(data: Any) -> str:
    """SHA-256 over name, dtype, shape and bytes of every non-label tensor."""
    h = hashlib.sha256()
    for name, t in sorted(graph_tensors(data).items()):
        t = t.detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def graph_wl_hash(data: Any, iterations: int = WL_ITERATIONS) -> str:
    """Node-order-invariant Weisfeiler-Lehman hash over features and typed edges.

    Two graphs that differ only by a node permutation get the same hash; equal
    WL hashes do not prove isomorphism, so this is reported as a structural
    near-duplicate signal, not used to define exact duplicates.
    """
    x = data.x.detach().cpu().numpy()
    labels = [hashlib.sha256(row.tobytes()).hexdigest()[:16] for row in x]
    ei = data.edge_index.detach().cpu().numpy()
    if getattr(data, "edge_attr", None) is not None and data.edge_attr.numel():
        et = data.edge_attr.detach().cpu().numpy().argmax(axis=1)
    else:
        et = np.zeros(ei.shape[1], dtype=np.int64)
    nbrs: list[list[tuple[int, int]]] = [[] for _ in labels]
    for s, d, t in zip(ei[0], ei[1], et):
        nbrs[int(d)].append((int(t), int(s)))
    for _ in range(iterations):
        labels = [
            hashlib.sha256(
                (labels[v] + "|" + ",".join(sorted(f"{t}:{labels[u]}" for t, u in nbrs[v])))
                .encode()
            ).hexdigest()[:16]
            for v in range(len(labels))
        ]
    return hashlib.sha256(
        f"{len(labels)}|{ei.shape[1]}|{','.join(sorted(labels))}".encode()
    ).hexdigest()


# ------------------------------------------------------------------
# Source mapping and known families
# ------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _solidifi_dirs() -> dict[str, Path]:
    return {d.name.lower().replace("-", "_"): d
            for d in SOLIDIFI_ROOT.iterdir() if d.is_dir()}


# data/build_function_dataset.py maps contract label -> SolidiFI directory;
# label-0 categories (TOD, Unchecked-Send, Unhandled-Exceptions, tx.origin)
# fall through to "first directory containing buggy_<N>.sol", which on the
# Windows build host (sorted directory listing) is Overflow-Underflow.
_BUILDER_LABEL_DIR = {1: "Re-entrancy", 2: "Overflow-Underflow", 3: "Timestamp-Dependency"}


def resolve_source(contract_stem: str, original_label: int | None = None) -> dict[str, Any]:
    """Source file, dataset and known family of a manifest contract_stem.

    SolidiFI injects each bug type into the same 50 base contracts, so
    solidifi_<type>_buggy_<N> for all seven types share known family
    solidifi_base_<N>. A SmartBugs curated file is its own known family.

    For SolidiFI, nominal_source_path is the file the stem names and
    source_path is the file the builder actually parsed (they differ for the
    label-0 categories; see _BUILDER_LABEL_DIR). Callers should confirm the
    mapping with function_in_source().
    """
    if contract_stem.startswith("solidifi_"):
        category, sep, n = contract_stem[len("solidifi_"):].rpartition("_buggy_")
        d = _solidifi_dirs().get(category) if sep else None
        nominal = d / f"buggy_{n}.sol" if d is not None else None
        parsed = None
        if sep and original_label is not None:
            if original_label in _BUILDER_LABEL_DIR:
                cands = [SOLIDIFI_ROOT / _BUILDER_LABEL_DIR[original_label] / f"buggy_{n}.sol"]
            else:
                cands = [p / f"buggy_{n}.sol" for p in sorted(SOLIDIFI_ROOT.iterdir()) if p.is_dir()]
            parsed = next((c for c in cands if c.is_file()), None)
        return {
            "dataset": "solidifi",
            "bug_category": d.name if d is not None else None,
            "nominal_source_path": nominal if nominal is not None and nominal.is_file() else None,
            "source_path": parsed,
            "known_family": f"solidifi_base_{int(n)}" if sep else None,
        }
    parts = contract_stem.split("_")
    for i in range(1, len(parts)):
        cand = SMARTBUGS_ROOT / "_".join(parts[:i]) / ("_".join(parts[i:]) + ".sol")
        if cand.is_file():
            return {
                "dataset": "smartbugs_curated",
                "bug_category": "_".join(parts[:i]),
                "nominal_source_path": cand,
                "source_path": cand,
                "known_family": f"smartbugs_{contract_stem}",
            }
    return {"dataset": "unknown", "bug_category": None, "nominal_source_path": None,
            "source_path": None, "known_family": None}


_UNNAMED_FUNCTIONS = {"", "constructor", "fallback", "receive", "fallback_receive"}


def function_in_source(function_name: str, source_text: str) -> bool | None:
    """Whether `function <name>` (or a modifier of that name) occurs in the source.

    Returns None for unnamed functions (constructor/fallback), which cannot be
    checked by name.
    """
    if function_name in _UNNAMED_FUNCTIONS:
        return None
    return re.search(rf"\b(function|modifier)\s+{re.escape(function_name)}\b",
                     source_text) is not None


def normalised_lines(text: str) -> list[str]:
    """Source lines with // comments, block comments and whitespace runs removed."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    out = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", re.sub(r"//.*", "", line)).strip()
        if line:
            out.append(line)
    return out


def _solidifi_injected_lines(sol: Path) -> set[int]:
    """1-based line numbers of injected snippets listed in BugLog_<N>.csv."""
    log = sol.parent / sol.name.replace("buggy_", "BugLog_").replace(".sol", ".csv")
    drop: set[int] = set()
    if not log.is_file():
        return drop
    with open(log, errors="replace") as f:
        rows = csv.reader(f)
        next(rows, None)
        for row in rows:
            if row and row[0].strip().isdigit():
                loc, length = int(row[0]), int(row[1])
                drop.update(range(loc, loc + length))
    return drop


def solidifi_base_lines(n: int) -> dict[str, Any]:
    """Base-contract line set of SolidiFI contract N with injected snippets removed.

    Returns the line set shared by all seven variants and whether the seven
    stripped variants are identical (the BugLog offsets are inexact for a few
    contracts, so a small residue of injected lines can remain).
    """
    variants = []
    for d in sorted(SOLIDIFI_ROOT.iterdir()):
        sol = d / f"buggy_{n}.sol"
        if not sol.is_file():
            continue
        drop = _solidifi_injected_lines(sol)
        raw = sol.read_text(errors="replace").splitlines()
        variants.append(normalised_lines("\n".join(
            l for i, l in enumerate(raw, 1) if i not in drop)))
    sets = [set(v) for v in variants]
    core = set.intersection(*sets) if sets else set()
    union = set.union(*sets) if sets else set()
    return {
        "lines": core,
        "num_variants": len(variants),
        "variants_identical": len({"\n".join(v) for v in variants}) == 1,
        "variant_jaccard": len(core) / max(1, len(union)),
    }


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


class UnionFind:
    def __init__(self, items: Iterable[str]):
        self.parent = {i: i for i in items}

    def find(self, i: str) -> str:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for i in self.parent:
            out[self.find(i)].append(i)
        return {k: sorted(v) for k, v in out.items()}


def merge_clone_families(
    base_lines: dict[str, set[str]], threshold: float = CLONE_JACCARD
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Merge known families whose normalised source lines are near-clones.

    Returns (known_family -> family_id, list of merging edges). The family_id
    is the lexicographically smallest member, prefixed "fam:".
    """
    names = sorted(base_lines)
    uf = UnionFind(names)
    edges = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            j = jaccard(base_lines[a], base_lines[b])
            if j >= threshold:
                uf.union(a, b)
                edges.append({"a": a, "b": b, "jaccard": round(j, 4)})
    mapping = {}
    for root, members in uf.groups().items():
        for m in members:
            mapping[m] = "fam:" + members[0]
    return mapping, edges


# ------------------------------------------------------------------
# Split assignment
# ------------------------------------------------------------------

def _class_matrix(groups: list[str], counts: dict[str, Counter]) -> np.ndarray:
    return np.array([[counts[g].get(c, 0) for c in LABEL_NAMES] for g in groups],
                    dtype=np.float64)


def search_group_split(
    groups: list[str],
    counts: dict[str, Counter],
    targets: dict[str, float],
    seed: int,
    candidates: int,
    eval_exclusion: Any = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Assign whole groups to splits, choosing the most class-balanced candidate.

    Each candidate is a seeded random permutation of the groups, cut by
    cumulative graph count at the target fractions. The cost is the summed
    absolute deviation of every split's per-class share from its target,
    measured after eval_exclusion(assignment) removes duplicated eval graphs
    when it is given. Deterministic for a fixed (groups, seed, candidates).
    """
    rng = random.Random(seed)
    mat = _class_matrix(groups, counts)
    class_tot = mat.sum(axis=0)
    names = list(SPLITS)
    tgt = np.array([targets[s] for s in names])
    best: tuple[float, dict[str, str], dict[str, Any]] | None = None
    order = list(range(len(groups)))
    for k in range(candidates):
        rng.shuffle(order)
        sizes = mat[order].sum(axis=1)
        cum = np.cumsum(sizes) / sizes.sum()
        cut1 = targets["train"]
        cut2 = targets["train"] + targets["val"]
        assign = {}
        for pos, gi in enumerate(order):
            mid = cum[pos] - sizes[pos] / (2 * sizes.sum())
            assign[groups[gi]] = "train" if mid < cut1 else ("val" if mid < cut2 else "test")
        if len({assign[g] for g in groups}) < 3:
            continue
        per_split = np.zeros((3, mat.shape[1]))
        for gi, g in enumerate(groups):
            per_split[names.index(assign[g])] += mat[gi]
        if eval_exclusion is not None:
            per_split -= eval_exclusion(assign)
        if (per_split[1:] <= 0).any():
            continue  # every class must remain in val and test
        share = per_split / class_tot
        cost = float(np.abs(share - tgt[:, None]).sum())
        if best is None or cost < best[0]:
            best = (cost, dict(assign), {"candidate": k, "cost": round(cost, 6)})
    if best is None:
        raise RuntimeError("no candidate split keeps every class in val and test")
    return best[1], best[2]


def manifest_hash(entries: list[dict[str, Any]]) -> str:
    """SHA-256 over the sorted (graph_id, label, content hash) triples."""
    rows = sorted((e["graph_id"], int(e["label"]), e["content_sha256"]) for e in entries)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def load_split(split_dir: str | Path, split: str, verify: bool = True) -> list[dict[str, Any]]:
    """Load one fixed split manifest; optionally check its recorded hash."""
    split_dir = Path(split_dir)
    with open(split_dir / f"{split}.json") as f:
        doc = json.load(f)
    entries = doc["entries"]
    if verify and manifest_hash(entries) != doc["manifest_sha256"]:
        raise ValueError(f"{split_dir / split}.json: entries do not match manifest_sha256")
    return entries
