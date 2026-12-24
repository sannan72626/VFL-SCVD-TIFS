"""fgat-v3 sparse storage, identity hashes and manifest loading (src/dataset_v3.py)."""

import json

import pytest
import torch
from torch_geometric.data import Data

from src import dataset_v3 as D
from src import graph_v3 as G


def toy(seed=0, n=6):
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(n, G.FEATURE_DIM)
    x[torch.arange(n), torch.randint(0, G.FEATURE_DIM, (n,), generator=g)] = 1.0
    x[:, -1] = torch.arange(n) / 32.0
    ei = torch.randint(0, n, (2, 2 * n), generator=g)
    return Data(x=x, edge_index=ei, edge_type=torch.randint(0, G.NUM_RELATIONS, (2 * n,), generator=g))


def test_pack_unpack_is_lossless_and_hash_stable():
    d = toy()
    u = D.unpack(D.pack(d), label=2)
    assert torch.equal(u.x, d.x) and torch.equal(u.edge_index, d.edge_index)
    assert torch.equal(u.edge_type, d.edge_type) and int(u.y) == 2
    assert D.exact_input_hash(u) == D.exact_input_hash(d)
    assert D.canonical_input_hash(u) == G.model_input_hash(d)


def test_canonical_hash_ignores_edge_order_but_exact_hash_does_not():
    d = toy()
    perm = torch.randperm(d.edge_index.shape[1], generator=torch.Generator().manual_seed(1))
    e = Data(x=d.x, edge_index=d.edge_index[:, perm], edge_type=d.edge_type[perm])
    assert D.canonical_input_hash(e) == D.canonical_input_hash(d)
    assert D.exact_input_hash(e) != D.exact_input_hash(d)
    assert D.typed_wl_hash(e) == D.typed_wl_hash(d)


def test_save_refuses_overwrite_and_load_checks_hash(tmp_path):
    d, p = toy(), tmp_path / "g.pt"
    D.save_graph(D.pack(d), p)
    with pytest.raises(FileExistsError):
        D.save_graph(D.pack(d), p)
    D.load_graph(p, G.model_input_hash(d))
    with pytest.raises(D.DatasetIntegrityError):
        D.load_graph(p, G.model_input_hash(toy(1)))


def _manifest(tmp_path, **over):
    d, p = toy(), tmp_path / "g.pt"
    fsha = D.save_graph(D.pack(d), p)
    e = {"function_id": "f#fn0", "graph_path": "g.pt", "label": 1,
         "model_input_sha256": G.model_input_hash(d), "graph_file_sha256": fsha}
    doc = {"representation": G.REPRESENTATION_VERSION, "storage_format": D.STORAGE_FORMAT,
           "entries": [e], "manifest_sha256": D.manifest_sha256([e])}
    doc.update(over)
    m = tmp_path / "m.json"
    m.write_text(json.dumps(doc))
    return m, doc


def test_load_manifest_accepts_a_consistent_manifest(tmp_path):
    m, _ = _manifest(tmp_path)
    (g,) = D.load_manifest(m, root=tmp_path)
    assert int(g.y) == 1 and g.function_id == "f#fn0"


@pytest.mark.parametrize("over, match", [
    ({"representation": "fgat-v2"}, "representation"),
    ({"storage_format": "dense"}, "storage format"),
    ({"manifest_sha256": "0" * 64}, "manifest_sha256"),
])
def test_load_manifest_refuses_foreign_or_edited_manifests(tmp_path, over, match):
    m, _ = _manifest(tmp_path, **over)
    with pytest.raises(D.DatasetIntegrityError, match=match):
        D.load_manifest(m, root=tmp_path)


def test_load_manifest_refuses_unlabelled_entries_and_changed_graphs(tmp_path):
    m, doc = _manifest(tmp_path)
    doc["entries"][0]["label"] = None
    doc["manifest_sha256"] = D.manifest_sha256(doc["entries"])
    m.write_text(json.dumps(doc))
    with pytest.raises(D.DatasetIntegrityError, match="no supervised label"):
        D.load_manifest(m, root=tmp_path)

    other = tmp_path / "other"
    other.mkdir()
    m, _ = _manifest(other)
    (other / "g.pt").unlink()
    torch.save(D.pack(toy(3)), other / "g.pt")       # graph replaced after the manifest froze
    with pytest.raises(D.DatasetIntegrityError, match="model input"):
        D.load_manifest(m, root=other)
