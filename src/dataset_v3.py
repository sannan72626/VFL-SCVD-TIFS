"""Storage, identity and loading of the fgat-v3 function-graph dataset (Phase 2E).

A stored graph is a dict of tensors (loadable with ``weights_only=True``):

    x_row, x_col  int16   coordinates of the non-zero entries of x
    x_val         float32 their values (one-hot 1.0, depth k/32)
    num_nodes     int64   scalar
    edge_index    int64   [2, E]
    edge_type     int64   [E]   relation ids 0..NUM_RELATIONS-1 (src/graph_v3.py)

``unpack`` rebuilds the dense float32 x exactly, so ``G.model_input_hash`` of
the reloaded graph equals the hash recorded at build time; ``load_graph``
checks that whenever an expected hash is given.

Identity levels (strict to loose):
  exact_input       x, edge_index and edge_type bytes in stored order
  canonical_input   G.model_input_hash: x plus the sorted typed-edge multiset
                    (relation-wise aggregation cannot see edge order)
  typed_wl          Weisfeiler-Lehman hash over x rows and typed edges
                    (near-duplicate signal; VF2 confirms isomorphism)
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from src import graph_v3 as G

STORAGE_FORMAT = "fgat-v3-sparse-1"
WL_ITERATIONS = 4
ROOT = Path(__file__).resolve().parent.parent


class DatasetIntegrityError(RuntimeError):
    pass


def pack(data) -> dict:
    x = data.x.detach().cpu()
    if x.shape[1] != G.FEATURE_DIM:
        raise ValueError(f"x has {x.shape[1]} columns, fgat-v3.0 has {G.FEATURE_DIM}")
    if x.shape[0] >= 2 ** 15:
        raise ValueError("too many nodes for int16 row indices")
    nz = x.nonzero(as_tuple=True)
    return {"x_row": nz[0].to(torch.int16), "x_col": nz[1].to(torch.int16),
            "x_val": x[nz].to(torch.float32).contiguous(),
            "num_nodes": torch.tensor(x.shape[0], dtype=torch.int64),
            "edge_index": data.edge_index.detach().cpu().to(torch.int64).contiguous(),
            "edge_type": data.edge_type.detach().cpu().to(torch.int64).contiguous()}


def unpack(obj: dict, label: int = -1):
    from torch_geometric.data import Data
    n = int(obj["num_nodes"])
    x = torch.zeros((n, G.FEATURE_DIM), dtype=torch.float32)
    x[obj["x_row"].long(), obj["x_col"].long()] = obj["x_val"]
    return Data(x=x, edge_index=obj["edge_index"], edge_type=obj["edge_type"],
                y=torch.tensor([label], dtype=torch.long))


def exact_input_hash(data) -> str:
    h = hashlib.sha256()
    for name in ("x", "edge_index", "edge_type"):
        t = getattr(data, name).detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def canonical_input_hash(data) -> str:
    return G.model_input_hash(data)


def _typed_nx(data):
    import networkx as nx
    gx = nx.DiGraph()
    for i, row in enumerate(data.x.numpy()):
        gx.add_node(i, f=hashlib.sha1(row.tobytes()).hexdigest())
    ms = defaultdict(list)
    for s, t, et in zip(data.edge_index[0].tolist(), data.edge_index[1].tolist(),
                        data.edge_type.tolist()):
        ms[(s, t)].append(et)
    for (s, t), ets in ms.items():           # parallel typed edges as one multiset label
        gx.add_edge(s, t, t=",".join(map(str, sorted(ets))))
    return gx


def typed_wl_hash(data, iterations: int = WL_ITERATIONS) -> str:
    """As scripts/phase2d_representation_audit.py collisions(): typed WL, 4 iterations."""
    import networkx as nx
    return nx.weisfeiler_lehman_graph_hash(_typed_nx(data), node_attr="f", edge_attr="t",
                                           iterations=iterations)


def wl_label_set(data, iterations: int = 2) -> frozenset:
    """Union of typed WL node labels over iterations 0..k (for Jaccard near-duplicates)."""
    labels = [hashlib.sha1(r.tobytes()).hexdigest()[:12] for r in data.x.numpy()]
    inc = defaultdict(list)
    for s, t, r in zip(data.edge_index[0].tolist(), data.edge_index[1].tolist(),
                       data.edge_type.tolist()):
        inc[t].append((r, s))
    out = set(labels)
    for _ in range(iterations):
        labels = [hashlib.sha1((labels[v] + "|" + ",".join(sorted(
            f"{r}:{labels[s]}" for r, s in inc[v]))).encode()).hexdigest()[:12]
            for v in range(len(labels))]
        out |= set(labels)
    return frozenset(out)


def save_graph(obj: dict, path: Path) -> str:
    if path.exists():
        raise FileExistsError(f"{path} exists; refusing to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_graph(path: Path, expected_model_input_sha256: Optional[str] = None,
               label: int = -1):
    obj = torch.load(path, weights_only=True)
    data = unpack(obj, label)
    if expected_model_input_sha256 is not None:
        got = G.model_input_hash(data)
        if got != expected_model_input_sha256:
            raise DatasetIntegrityError(f"{path}: model input {got[:12]} != recorded "
                                        f"{expected_model_input_sha256[:12]}")
    return data


MANIFEST_KEYS = ("function_id", "graph_path", "label", "model_input_sha256", "graph_file_sha256")


def manifest_sha256(entries: list[dict]) -> str:
    """SHA-256 over the sorted (function_id, graph_path, label, model input, file) tuples."""
    rows = sorted([e[k] for k in MANIFEST_KEYS] for e in entries)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def load_manifest(manifest: Path, root: Path = ROOT, verify: bool = True) -> list:
    """Graphs of an fgat_v3 split manifest with y set from the manifest label.

    Refuses a manifest of another representation or storage format, entries
    that do not match the recorded manifest_sha256, an entry without a
    supervised label, and any graph whose reloaded model input does not match
    its entry.
    """
    doc = json.loads(Path(manifest).read_text())
    if doc.get("representation") != G.REPRESENTATION_VERSION:
        raise DatasetIntegrityError(f"{manifest}: representation {doc.get('representation')!r}"
                                    f" is not {G.REPRESENTATION_VERSION}")
    if doc.get("storage_format") != STORAGE_FORMAT:
        raise DatasetIntegrityError(f"{manifest}: storage format {doc.get('storage_format')!r}")
    if verify and manifest_sha256(doc["entries"]) != doc.get("manifest_sha256"):
        raise DatasetIntegrityError(f"{manifest}: entries do not match manifest_sha256")
    out = []
    for e in doc["entries"]:
        if e.get("label") not in (0, 1, 2, 3):
            raise DatasetIntegrityError(f"{e.get('function_id')}: no supervised label")
        d = load_graph(root / e["graph_path"],
                       e["model_input_sha256"] if verify else None, e["label"])
        d.function_id = e["function_id"]
        out.append(d)
    return out


def describe_storage() -> dict[str, Any]:
    return {"storage_format": STORAGE_FORMAT, "representation": G.REPRESENTATION_VERSION,
            "feature_dim": G.FEATURE_DIM, "num_relations": G.NUM_RELATIONS,
            "relations": [G.relation_name(r) for r in range(G.NUM_RELATIONS)],
            "wl_iterations": WL_ITERATIONS}
