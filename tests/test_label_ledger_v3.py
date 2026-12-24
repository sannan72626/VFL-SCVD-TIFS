"""Consistency of the Phase 2D v3 label ledger with the v2 ledger it refines."""

import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
V3 = ROOT / "phase2d" / "label_ledger_v3.json"
V2 = ROOT / "data" / "function_graphs_v2" / "label_ledger.json"

pytestmark = pytest.mark.skipif(not (V3.exists() and V2.exists()), reason="ledgers not present")


@pytest.fixture(scope="module")
def ledgers():
    v2 = {r["function_id"]: r for r in json.loads(V2.read_text())}
    v3 = {r["function_id"]: r for r in json.loads(V3.read_text())}
    return v2, v3


def test_same_rows_and_provenance_preserved(ledgers):
    v2, v3 = ledgers
    assert set(v2) == set(v3)
    for fid, r in v3.items():
        for k, v in r["v2"].items():
            assert v2[fid][k] == v, (fid, k)


def test_labels_only_kept_or_withheld(ledgers):
    v2, v3 = ledgers
    for fid, r in v3.items():
        if r["label_v3"] is None:
            continue
        assert r["role"] in ("sink", "sink_interprocedural", "negative")
        assert r["label_v3"] == (0 if r["role"] == "negative" else v2[fid]["label"])


def test_arithmetic_helpers_are_span_members(ledgers):
    _, v3 = ledgers
    span = [r for r in v3.values() if r["role"] == "span_member"]
    assert len(span) == 304
    assert all(r["task_class"] == 2 and r["function_name"].startswith("withdraw_") for r in span)
    assert all(r["label_v3"] is None for r in span)


def test_every_in_task_positive_has_a_role(ledgers):
    _, v3 = ledgers
    roles = Counter(r["role"] for r in v3.values() if r["v2"]["status"] == "positive"
                    and r["task_class"] is not None)
    assert set(roles) <= {"sink", "sink_interprocedural", "span_member"}
    assert sum(roles.values()) == 4166
