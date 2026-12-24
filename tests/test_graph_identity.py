"""Model-input identity ignores what FunctionGAT ignores, and nothing else."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torch_geometric")
from torch_geometric.data import Data  # noqa: E402

from src import graph_identity as gi  # noqa: E402
from src.splits import graph_content_hash  # noqa: E402


def _g(edges, attr=None, x=None):
    x = x if x is not None else torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
    ei = torch.tensor(edges, dtype=torch.long).t().contiguous()
    ea = attr if attr is not None else torch.zeros(ei.shape[1], 4)
    return Data(x=x, edge_index=ei, edge_attr=ea, y=torch.tensor([0]))


def test_edge_attr_and_label_do_not_change_model_input():
    a = _g([[0, 1], [1, 2]])
    b = _g([[0, 1], [1, 2]], attr=torch.ones(2, 4))
    b.y = torch.tensor([3])
    assert graph_content_hash(a) != graph_content_hash(b)
    assert gi.exact_model_input_hash(a) == gi.exact_model_input_hash(b)


def test_edge_order_changes_exact_but_not_canonical_hash():
    a, b = _g([[0, 1], [1, 2]]), _g([[1, 2], [0, 1]])
    assert gi.exact_model_input_hash(a) != gi.exact_model_input_hash(b)
    assert gi.canonical_model_input_hash(a) == gi.canonical_model_input_hash(b)


def test_node_permutation_is_caught_by_wl_and_confirmed_by_isomorphism():
    a = _g([[0, 1], [1, 2]])
    perm = torch.tensor([2, 0, 1])          # new node i is old node perm[i]
    inv = torch.argsort(perm)
    b = _g([[int(inv[0]), int(inv[1])], [int(inv[1]), int(inv[2])]], x=a.x[perm])
    assert gi.canonical_model_input_hash(a) != gi.canonical_model_input_hash(b)
    assert gi.wl_model_input_hash(a) == gi.wl_model_input_hash(b)
    assert gi.isomorphic(a, b)


def test_different_edges_or_multiplicity_are_not_isomorphic():
    a = _g([[0, 1], [1, 2]])
    assert not gi.isomorphic(a, _g([[0, 2], [1, 2]]))
    assert not gi.isomorphic(_g([[0, 1], [0, 1], [1, 2]]), _g([[0, 1], [1, 2], [1, 2]]))
