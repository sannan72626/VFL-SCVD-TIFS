"""fgat_v2 split invariants and the confirmatory-readiness flag (Phase 2B)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
V1 = ROOT / "data" / "splits" / "fgat_v1"
V2 = ROOT / "data" / "splits" / "fgat_v2"
GRAPHS = ROOT / "data" / "function_graphs_v2"

pytestmark = pytest.mark.skipif(not (V2 / "split_report.json").is_file(),
                                reason="fgat_v2 splits not built")


@pytest.fixture(scope="module")
def splits():
    from src.splits import load_split
    return {s: load_split(V2, s) for s in ("train", "val", "test")}


def test_v2_report_is_not_confirmatory_eligible():
    from src.graph_data import split_record
    rec = split_record(V2)
    assert rec["confirmatory_eligible"] is False and rec["readiness_blockers"]


@pytest.mark.skipif(not (V1 / "split_report.json").is_file(), reason="fgat_v1 not present")
def test_v1_without_readiness_flag_is_not_eligible():
    from src.graph_data import split_record
    assert split_record(V1)["confirmatory_eligible"] is False


@pytest.mark.parametrize("key", ["family_id", "source_sha256", "isomorphic_input", "unit"])
def test_splits_are_disjoint(splits, key):
    vals = {s: {e[key] for e in rows if e.get(key)} for s, rows in splits.items()}
    assert not vals["train"] & vals["val"]
    assert not vals["train"] & vals["test"]
    assert not vals["val"] & vals["test"]


def test_eval_splits_hold_one_row_per_model_input(splits):
    for s in ("val", "test"):
        isos = [e["isomorphic_input"] for e in splits[s]]
        assert len(isos) == len(set(isos))


def test_only_source_resolved_labels_enter_splits(splits):
    ledger = {r["function_id"]: r for r in json.loads((GRAPHS / "label_ledger.json").read_text())}
    for rows in splits.values():
        for e in rows:
            r = ledger[e["function_id"]]
            assert r["status"] in ("positive", "negative") and r["label"] == e["label"]


def test_fltrust_root_is_empty():
    from src.splits import load_split
    assert load_split(V2, "fltrust_root") == []
