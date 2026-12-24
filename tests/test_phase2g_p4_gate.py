"""Phase 2G P4 gate: kappa cross-checked against scikit-learn, the 0.70 gate, refusal paths.

All labels below are synthetic test fixtures, not annotations of any real item.
"""

import csv
import importlib.util
import random
from pathlib import Path

import pytest
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("p2g_gate", ROOT / "scripts" / "phase2g_p4_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

LABELS = ("VULNERABLE", "NOT_VULNERABLE", "UNDETERMINABLE")


def write(tmp_path, questions, a, b, sinks_a=None, sinks_b=None):
    ids = [f"Q-{i:03d}" for i in range(1, len(questions) + 1)]
    with open(tmp_path / "items.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item_id", "question"])
        w.writerows(zip(ids, questions))
    for name, labels, sinks in (("A", a, sinks_a), ("B", b, sinks_b)):
        with open(tmp_path / f"annotations_{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["item_id", "question", "label", "sink_lines", "subtype", "confidence", "rationale", "notes"])
            w.writerows((i, q, l, (sinks or [""] * len(ids))[n], "", "2", name, "")
                        for n, (i, q, l) in enumerate(zip(ids, questions, labels)))
    return tmp_path / "items.csv", tmp_path / "annotations_A.csv", tmp_path / "annotations_B.csv"


@pytest.mark.parametrize("seed", range(20))
def test_kappa_matches_sklearn(seed):
    rng = random.Random(seed)
    n = rng.randint(5, 60)
    a = [rng.choice(LABELS) for _ in range(n)]
    b = [x if rng.random() < 0.6 else rng.choice(LABELS) for x in a]
    k, note = gate.p2f.cohen_kappa(a, b)
    if note is None:
        assert k == pytest.approx(cohen_kappa_score(a, b))
    kb, noteb = gate.p2f.cohen_kappa(gate.binary(a), gate.binary(b))
    if noteb is None:
        assert kb == pytest.approx(cohen_kappa_score(gate.binary(a), gate.binary(b)))


def test_threshold_is_the_phase2c_value():
    assert gate.KAPPA_MIN == 0.70


def test_pabak_known_values():
    assert gate.pabak(["V", "R", "V", "R"], ["V", "R", "R", "R"], 2) == pytest.approx(0.5)
    assert gate.pabak(["a", "b", "c"], ["a", "b", "c"], 3) == pytest.approx(1.0)


def test_sink_line_parsing():
    assert gate.sink_lines("12, 14-16;20") == {12, 14, 15, 16, 20}
    assert gate.sink_lines("") == set()


def test_gate_fails_below_threshold_and_lists_disagreements(tmp_path):
    q = ["reentrancy"] * 10
    a = ["VULNERABLE"] * 5 + ["NOT_VULNERABLE"] * 5
    b = ["VULNERABLE"] * 3 + ["NOT_VULNERABLE"] * 2 + ["VULNERABLE"] * 2 + ["NOT_VULNERABLE"] * 3
    out, sheet = gate.evaluate(*write(tmp_path, q, a, b))
    r = out["per_class"]["reentrancy"]
    assert r["kappa_3label"] == pytest.approx(cohen_kappa_score(a, b))
    assert r["gate_pass"] is False and out["p4_gate"].startswith("FAIL")
    assert r["adjudication_rate"] == pytest.approx(0.4)
    assert [s["item_id"] for s in sheet] == r["disagreements"] and all(s["adjudicated_label"] == "" for s in sheet)


def test_gate_passes_only_when_every_class_passes(tmp_path):
    q = ["reentrancy"] * 10 + ["arithmetic"] * 10
    good = ["VULNERABLE"] * 5 + ["NOT_VULNERABLE"] * 5
    a = good + good
    b = good + ["VULNERABLE"] * 5 + ["NOT_VULNERABLE"] * 4 + ["UNDETERMINABLE"]
    out, _ = gate.evaluate(*write(tmp_path, q, a, b))
    assert out["per_class"]["reentrancy"]["gate_pass"] is True
    assert out["per_class"]["arithmetic"]["kappa_3label"] >= 0.70
    assert out["p4_gate"] == "PASS"
    assert out["per_class"]["arithmetic"]["undeterminable_rate_B"] == pytest.approx(0.1)


def test_undefined_kappa_fails_gate(tmp_path):
    q = ["arithmetic"] * 4
    a = ["NOT_VULNERABLE"] * 4
    b = ["NOT_VULNERABLE"] * 3 + ["VULNERABLE"]
    out, _ = gate.evaluate(*write(tmp_path, q, a, b))
    assert out["per_class"]["arithmetic"]["gate_pass"] is False


def test_cluster_bootstrap_and_sink_overlap(tmp_path):
    q = ["reentrancy"] * 6
    a = ["VULNERABLE", "VULNERABLE", "NOT_VULNERABLE", "NOT_VULNERABLE", "VULNERABLE", "NOT_VULNERABLE"]
    b = list(a)
    b[5] = "UNDETERMINABLE"
    paths = write(tmp_path, q, a, b, sinks_a=["3", "4-5", "", "", "7", ""], sinks_b=["3", "6", "", "", "7", ""])
    with open(tmp_path / "clusters.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item_id", "cluster"])
        w.writerows((f"Q-{i:03d}", "fam1" if i <= 3 else "fam2") for i in range(1, 7))
    out, _ = gate.evaluate(*paths, tmp_path / "clusters.csv")
    r = out["per_class"]["reentrancy"]
    assert r["bootstrap_clusters"]["groups"] == 2
    assert r["sink_line_jaccard_on_agreed_vulnerable"]["share_with_any_overlap"] == pytest.approx(2 / 3)


def test_blank_and_identical_refused(tmp_path):
    with pytest.raises(ValueError, match="blank label"):
        gate.evaluate(*write(tmp_path, ["arithmetic"] * 2, ["", ""], ["VULNERABLE", "NOT_VULNERABLE"]))
    items, a, _ = write(tmp_path, ["arithmetic"] * 2, ["VULNERABLE"] * 2, ["VULNERABLE"] * 2)
    with pytest.raises(ValueError, match="identical"):
        gate.evaluate(items, a, a)


def test_v2_bundle_template_is_blank_and_blocked():
    ann = ROOT / "phase2g" / "annotation_bundle_v2" / "annotator"
    if not ann.exists():
        pytest.skip("v2 bundle not built")
    t = ann / "answer_template.csv"
    with pytest.raises(ValueError, match="identical|blank label"):
        gate.evaluate(ann / "items.csv", t, t)
