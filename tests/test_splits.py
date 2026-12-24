"""Fixed split manifests: hashing, tamper detection, source mapping, disjointness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src import splits as S

SPLIT_DIR = S.ROOT / "data" / "splits" / "fgat_v1"


class _G:
    """Minimal stand-in for a PyG Data object (graph_tensors uses .to_dict())."""

    def __init__(self, **t):
        self._t = t

    def to_dict(self):
        return dict(self._t)


def test_manifest_hash_ignores_order_and_detects_label_change():
    a = [{"graph_id": "g1", "label": 0, "content_sha256": "x"},
         {"graph_id": "g2", "label": 1, "content_sha256": "y"}]
    assert S.manifest_hash(a) == S.manifest_hash(list(reversed(a)))
    b = [dict(a[0]), {**a[1], "label": 2}]
    assert S.manifest_hash(a) != S.manifest_hash(b)


def test_load_split_rejects_edited_entries(tmp_path):
    entries = [{"graph_id": "g1", "label": 0, "content_sha256": "x"}]
    doc = {"entries": entries, "manifest_sha256": S.manifest_hash(entries)}
    (tmp_path / "val.json").write_text(json.dumps(doc))
    assert S.load_split(tmp_path, "val") == entries
    doc["entries"] = [{**entries[0], "label": 1}]
    (tmp_path / "val.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        S.load_split(tmp_path, "val")


def test_content_hash_covers_edges_and_ignores_y():
    x = torch.ones(3, 2)
    e1 = torch.tensor([[0, 1], [1, 2]])
    e2 = torch.tensor([[0, 2], [1, 2]])
    g1 = _G(x=x, edge_index=e1, y=torch.tensor([0]))
    g2 = _G(x=x, edge_index=e2, y=torch.tensor([0]))
    g3 = _G(x=x, edge_index=e1, y=torch.tensor([3]))
    assert S.graph_content_hash(g1) != S.graph_content_hash(g2)
    assert S.graph_content_hash(g1) == S.graph_content_hash(g3)


@pytest.mark.skipif(not S.SOLIDIFI_ROOT.is_dir(), reason="SolidiFI sources not present")
def test_label0_solidifi_stem_maps_to_the_file_actually_parsed():
    r = S.resolve_source("solidifi_tod_buggy_1", original_label=0)
    assert r["known_family"] == "solidifi_base_1"
    assert r["nominal_source_path"].parent.name == "TOD"
    assert r["source_path"].parent.name == "Overflow-Underflow"
    r = S.resolve_source("solidifi_re_entrancy_buggy_1", original_label=1)
    assert r["source_path"] == r["nominal_source_path"]


@pytest.mark.skipif(not SPLIT_DIR.is_dir(), reason="data/splits/fgat_v1 not built")
def test_fixed_manifests_are_disjoint():
    rows = {s: S.load_split(SPLIT_DIR, s) for s in
            ("train", "val", "test", "client_train", "fltrust_root")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test"),
                 ("client_train", "fltrust_root")):
        for key in ("graph_id", "family_id", "contract_stem", "source_sha256"):
            assert not ({e[key] for e in rows[a]} & {e[key] for e in rows[b]}), (a, b, key)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not ({e["content_sha256"] for e in rows[a]} & {e["content_sha256"] for e in rows[b]})
    assert ({e["graph_id"] for e in rows["client_train"]} | {e["graph_id"] for e in rows["fltrust_root"]}
            == {e["graph_id"] for e in rows["train"]})
    excluded = json.loads((SPLIT_DIR / "exclusions.json").read_text())
    used = set().union(*({e["graph_id"] for e in rows[s]} for s in ("train", "val", "test")))
    assert not used & {x["graph_id"] for x in excluded}
