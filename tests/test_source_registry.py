"""Explicit source resolution and source-level ground truth (Phase 2B)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from src import source_registry as sr

pytestmark = pytest.mark.skipif(not sr.SOLIDIFI_ROOT.is_dir() or not sr.SMARTBUGS_ROOT.is_dir(),
                                reason="SolidiFI / SmartBugs source trees not present")
V2 = sr.ROOT / "data" / "function_graphs_v2"
CATEGORIES = sorted(sr.SOLIDIFI_CATEGORIES)


@pytest.mark.parametrize("category", CATEGORIES)
def test_every_solidifi_category_resolves_to_its_own_directory(category):
    token = sr.SOLIDIFI_CATEGORIES[category].stem_token
    ref = sr.resolve_stem(f"solidifi_{token}_buggy_7")
    assert ref.path == f"data/solidifi_repo/buggy_contracts/{category}/buggy_7.sol"
    assert (ref.dataset, ref.category, ref.family) == ("solidifi", category, "solidifi_base_7")


@pytest.mark.parametrize("category", ["TOD", "Unchecked-Send", "Unhandled-Exceptions", "tx.origin"])
def test_historical_builder_no_longer_substitutes_overflow_underflow(category):
    """The bug: label-0 stems fell through to Overflow-Underflow/buggy_<N>.sol."""
    sys.path.insert(0, str(sr.ROOT / "data"))
    import build_function_dataset as b
    token = sr.SOLIDIFI_CATEGORIES[category].stem_token
    entry = {"path": f"C:\\x\\solidifi_graph_dataset\\0\\{token}_buggy_3.pt", "label": 0}
    got = b.resolve_sol_path(entry, sr.SOLIDIFI_ROOT)
    assert got == sr.SOLIDIFI_ROOT / category / "buggy_3.sol"


@pytest.mark.parametrize("stem", ["access_control_mycontract", "time_manipulation_lottopollo",
                                  "unchecked_low_level_calls_lotto", "reentrancy_simple_dao"])
def test_curated_categories_containing_underscores_resolve(stem):
    ref = sr.resolve_stem(stem)
    assert ref.dataset == "smartbugs_curated"
    assert Path(ref.path).name == stem[len(ref.category) + 1:] + ".sol"


@pytest.mark.parametrize("stem", ["solidifi_unknown_buggy_1", "solidifi_tod_buggy_999",
                                  "solidifi_tod_bugy_1", "access_control_does_not_exist"])
def test_unknown_or_missing_sources_raise_instead_of_substituting(stem):
    with pytest.raises(sr.UnresolvedSource):
        sr.resolve_stem(stem)


def test_enumerated_sources_are_explicit_and_complete():
    refs = sr.enumerate_sources()
    solidifi = [r for r in refs if r.dataset == "solidifi"]
    assert len(solidifi) == 350 and len(refs) - len(solidifi) == 143
    assert len({r.path for r in refs}) == len(refs)
    for r in solidifi:
        assert Path(r.path).parent.name == r.category
    fams = {r.family for r in solidifi if r.path.endswith("/buggy_1.sol")}
    assert fams == {"solidifi_base_1"}


def test_buglog_span_is_one_based_and_inclusive():
    ref = sr.resolve_stem("solidifi_tod_buggy_1")
    first = sr.solidifi_injections(ref)[0]
    assert (first.start, first.end, first.bug_type, first.verified) == (142, 154, "TOD", True)
    lines = ref.abspath.read_text().splitlines()
    assert "winner_TOD13" in lines[first.start - 1] and lines[first.end - 1].strip() == "}"


def test_injection_templates_ignore_numeric_suffixes():
    ref = sr.resolve_stem("solidifi_tod_buggy_1")
    spans = {(i.start, i.end): i.template for i in sr.solidifi_injections(ref)}
    assert spans[(142, 154)] == spans[(378, 390)]   # winner_TOD13 vs winner_TOD27


def _fn(ref, name):
    for line_no, line in enumerate(ref.abspath.read_text().splitlines(), 1):
        if f"function {name}" in line:
            return line_no
    raise AssertionError(name)


def test_injected_out_of_task_function_is_never_negative():
    ref = sr.resolve_stem("solidifi_tod_buggy_1")
    truth = sr.solidifi_injections(ref)
    start = _fn(ref, "play_TOD13")
    d = sr.label_function(ref, start, start + 6, "function play_TOD13(bytes32 guess) public{}", truth)
    assert d["status"] == "out_of_task" and d["label"] is None


def test_in_task_injection_is_positive_and_base_function_negative():
    ref = sr.resolve_stem("solidifi_re_entrancy_buggy_1")
    truth = sr.solidifi_injections(ref)
    start = _fn(ref, "callme_re_ent7")
    pos = sr.label_function(ref, start, start + 6, "function callme_re_ent7() public{", truth)
    assert (pos["status"], pos["label"]) == ("positive", 1)
    neg = sr.label_function(ref, 21, 21, "function balanceOf(address _owner) public view;", truth)
    assert (neg["status"], neg["label"]) == ("negative", 0)


def test_marker_outside_every_span_is_unresolved():
    ref = sr.resolve_stem("solidifi_re_entrancy_buggy_1")
    d = sr.label_function(ref, 1, 2, "function x_re_ent99() public {}", [])
    assert d["status"] == "unresolved"


def test_smartbugs_inline_spellings_are_normalised():
    ref = sr.resolve_stem("time_manipulation_lottopollo")
    cats = {a.category for a in sr.smartbugs_annotations(ref)}
    assert cats == {"time_manipulation"}
    ref = sr.resolve_stem("unchecked_low_level_calls_lotto")
    assert {a.category for a in sr.smartbugs_annotations(ref)} == {"unchecked_low_level_calls"}


def test_smartbugs_other_category_is_out_of_task_not_clean():
    ref = sr.resolve_stem("access_control_mycontract")
    truth = sr.smartbugs_annotations(ref)
    line = truth[0].line
    d = sr.label_function(ref, line, line, "", truth)
    assert d["status"] == "out_of_task"


@pytest.mark.skipif(not (V2 / "functions.json").is_file(), reason="function_graphs_v2 not built")
def test_v2_graphs_come_from_the_file_they_name():
    funcs = json.loads((V2 / "functions.json").read_text())
    sha = {}
    for f in funcs:
        if f["path"] not in sha:
            sha[f["path"]] = hashlib.sha256((sr.ROOT / f["path"]).read_bytes()).hexdigest()
        assert f["source_sha256"] == sha[f["path"]]
        assert f"/{f['category']}/" in f["path"]
    tod1 = {f["function_name"] for f in funcs if f["path"].endswith("TOD/buggy_1.sol")}
    assert "play_TOD13" in tod1 and not any("intou" in n for n in tod1)


@pytest.mark.skipif(not (V2 / "label_ledger.json").is_file(), reason="label ledger not built")
def test_v2_ledger_has_no_label_for_out_of_task_or_unresolved():
    rows = json.loads((V2 / "label_ledger.json").read_text())
    for r in rows:
        assert (r["label"] is None) == (r["status"] in ("out_of_task", "unresolved"))
        if r["category"] in ("TOD", "Unchecked-Send", "Unhandled-Exceptions", "tx.origin"):
            assert r["label"] in (0, None)
