"""Phase 2F P4 kappa script: refusal of incomplete input and arithmetic of Cohen's kappa.

All labels below are synthetic test fixtures, not annotations of any real item.
"""

import csv
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("p2f_kappa", ROOT / "scripts" / "phase2f_annotation_kappa.py")
kappa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kappa)


def write_pkg(tmp_path, a_labels, b_labels, questions):
    ids = [f"P4-{i:03d}" for i in range(1, len(questions) + 1)]
    with open(tmp_path / "items.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item_id", "question"])
        w.writerows(zip(ids, questions))
    for name, labels in (("A", a_labels), ("B", b_labels)):
        with open(tmp_path / f"annotations_{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["item_id", "question", "label", "confidence", "rationale", "notes"])
            w.writerows((i, q, l, "", f"{name}", "") for i, q, l in zip(ids, questions, labels))
    return tmp_path


def test_kappa_known_value():
    # 2x2 table [[20,5],[10,15]]: po = 0.7, pe = 0.5, kappa = 0.4
    a = ["V"] * 25 + ["N"] * 25
    b = ["V"] * 20 + ["N"] * 5 + ["V"] * 10 + ["N"] * 15
    k, note = kappa.cohen_kappa(a, b)
    assert note is None and k == pytest.approx(0.4)


def test_kappa_undefined_when_single_label():
    k, note = kappa.cohen_kappa(["V", "V"], ["V", "V"])
    assert k is None and "undefined" in note


def test_blank_labels_refused(tmp_path):
    write_pkg(tmp_path, ["", ""], ["VULNERABLE", "NOT_VULNERABLE"], ["reentrancy", "reentrancy"])
    with pytest.raises(ValueError, match="blank label"):
        kappa.agreement(tmp_path)


def test_unknown_label_refused(tmp_path):
    write_pkg(tmp_path, ["YES", "NOT_VULNERABLE"], ["VULNERABLE", "NOT_VULNERABLE"], ["arithmetic"] * 2)
    with pytest.raises(ValueError, match="unknown label"):
        kappa.agreement(tmp_path)


def test_per_class_result_and_disagreements(tmp_path):
    q = ["reentrancy"] * 4 + ["arithmetic"] * 4
    a = ["VULNERABLE", "NOT_VULNERABLE", "VULNERABLE", "NOT_VULNERABLE"] * 2
    b = ["VULNERABLE", "NOT_VULNERABLE", "NOT_VULNERABLE", "NOT_VULNERABLE"] + a[4:]
    res = kappa.agreement(write_pkg(tmp_path, a, b, q))
    assert res["arithmetic"]["kappa_3label"] == pytest.approx(1.0)
    assert res["reentrancy"]["disagreements"] == ["P4-003"]
    assert res["reentrancy"]["kappa_3label"] == pytest.approx(0.5)


def test_package_annotations_are_blank_and_refused():
    pkg = ROOT / "phase2f" / "annotation_package"
    if not pkg.exists():
        pytest.skip("annotation package not built")
    with pytest.raises(ValueError, match="identical|blank label"):
        kappa.agreement(pkg)
