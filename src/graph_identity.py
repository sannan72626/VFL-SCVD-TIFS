"""Graph identity at the level the model actually sees (Phase 2B).

FunctionGAT.forward(x, edge_index, batch) never reads edge_attr, so two graphs
that differ only in edge_attr (or y) are the same model input. Four levels,
from strict to loose:

exact_model_input      bytes of x and edge_index, in stored order.
canonical_model_input  x bytes plus the sorted multiset of edges; GATConv
                       aggregates over incoming edges, so edge order does not
                       change the function the model computes.
wl_model_input         Weisfeiler-Lehman hash over x rows and untyped edges,
                       invariant to node permutation. Equal hashes are a
                       near-duplicate signal only; isomorphic() confirms.
isomorphic()           exact check (VF2, node features must be equal,
                       edge multiplicities must match).

graph_content_hash (src/splits.py, which also covers edge_attr) remains the
identity of the stored file.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any

import numpy as np
import torch

WL_ITERATIONS = 3


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().contiguous().numpy()


def exact_model_input_hash(data: Any) -> str:
    h = hashlib.sha256()
    for name in ("x", "edge_index"):
        t = getattr(data, name).detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def canonical_model_input_hash(data: Any) -> str:
    x, ei = _np(data.x), _np(data.edge_index)
    order = np.lexsort((ei[1], ei[0])) if ei.size else np.zeros(0, dtype=np.int64)
    h = hashlib.sha256()
    h.update(f"x|{x.dtype}|{x.shape}|".encode())
    h.update(x.tobytes())
    h.update(np.ascontiguousarray(ei[:, order]).astype(np.int64).tobytes())
    return h.hexdigest()


def wl_model_input_hash(data: Any, iterations: int = WL_ITERATIONS) -> str:
    x, ei = _np(data.x), _np(data.edge_index)
    labels = [hashlib.sha256(row.tobytes()).hexdigest()[:16] for row in x]
    nbrs: list[list[int]] = [[] for _ in labels]
    for s, d in zip(ei[0], ei[1]):
        nbrs[int(d)].append(int(s))
    for _ in range(iterations):
        labels = [
            hashlib.sha256((labels[v] + "|" + ",".join(sorted(labels[u] for u in nbrs[v])))
                           .encode()).hexdigest()[:16]
            for v in range(len(labels))
        ]
    return hashlib.sha256(
        f"{len(labels)}|{ei.shape[1]}|{','.join(sorted(labels))}".encode()).hexdigest()


def isomorphic(a: Any, b: Any) -> bool:
    """Whether two model inputs are isomorphic with equal node features and edge multiplicities."""
    import networkx as nx
    from networkx.algorithms.isomorphism import DiGraphMatcher

    def to_nx(d):
        x, ei = _np(d.x), _np(d.edge_index)
        g = nx.DiGraph()
        for i, row in enumerate(x):
            g.add_node(i, f=row.tobytes())
        for (s, t), m in Counter(zip(ei[0].tolist(), ei[1].tolist())).items():
            g.add_edge(s, t, m=m)
        return g

    ga, gb = to_nx(a), to_nx(b)
    if (ga.number_of_nodes(), ga.number_of_edges()) != (gb.number_of_nodes(), gb.number_of_edges()):
        return False
    return DiGraphMatcher(ga, gb, node_match=lambda p, q: p["f"] == q["f"],
                          edge_match=lambda p, q: p["m"] == q["m"]).is_isomorphic()
