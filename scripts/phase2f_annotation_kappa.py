"""Cohen's kappa per class for the Phase 2F two-annotator calibration (P4).

    env -u PURECHAIN_PRIVATE_KEY python3 -I -B scripts/phase2f_annotation_kappa.py <package_dir> <out.json>

Reads <package_dir>/{items.csv,annotations_A.csv,annotations_B.csv}. Refuses to
run if any label is blank or unknown, if the two files do not cover exactly the
items in items.csv, or if the two files are byte-identical. Reports, per question
class: n, raw agreement, Cohen's kappa over the three labels, kappa for
VULNERABLE vs the rest, and the disagreeing item ids for adjudication. Kappa is
None (with the reason) when expected agreement is 1. Writes <out.json>
(refuses to overwrite). Nothing is computed from blank or machine-proposed labels.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

LABELS = ("VULNERABLE", "NOT_VULNERABLE", "UNDETERMINABLE")


def cohen_kappa(a: list[str], b: list[str]) -> tuple[float | None, str | None]:
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("kappa needs two equal-length, non-empty label lists")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if pe == 1:
        return None, "undefined: both annotators used a single identical label (expected agreement 1)"
    return (po - pe) / (1 - pe), None


def read_labels(path: Path, items: dict[str, str]) -> dict[str, str]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    got = {r["item_id"]: r for r in rows}
    if len(got) != len(rows) or set(got) != set(items):
        raise ValueError(f"{path}: item ids do not match items.csv")
    out = {}
    for iid, r in got.items():
        lab = (r.get("label") or "").strip()
        if not lab:
            raise ValueError(f"{path}: blank label for {iid}; annotation incomplete")
        if lab not in LABELS:
            raise ValueError(f"{path}: unknown label {lab!r} for {iid}")
        if r["question"] != items[iid]:
            raise ValueError(f"{path}: question for {iid} differs from items.csv")
        out[iid] = lab
    return out


def agreement(pkg: Path) -> dict:
    with open(pkg / "items.csv", newline="") as fh:
        items = {r["item_id"]: r["question"] for r in csv.DictReader(fh)}
    pa, pb = pkg / "annotations_A.csv", pkg / "annotations_B.csv"
    if pa.read_bytes() == pb.read_bytes():
        raise ValueError("annotations_A.csv and annotations_B.csv are identical; not independent")
    la, lb = read_labels(pa, items), read_labels(pb, items)
    res = {}
    for cls in sorted(set(items.values())):
        ids = sorted(i for i, c in items.items() if c == cls)
        a, b = [la[i] for i in ids], [lb[i] for i in ids]
        k3, why3 = cohen_kappa(a, b)
        bin_a = ["V" if x == "VULNERABLE" else "R" for x in a]
        bin_b = ["V" if x == "VULNERABLE" else "R" for x in b]
        k2, why2 = cohen_kappa(bin_a, bin_b)
        res[cls] = {"n": len(ids), "raw_agreement": sum(x == y for x, y in zip(a, b)) / len(ids),
                    "kappa_3label": k3, "kappa_3label_note": why3,
                    "kappa_vulnerable_vs_rest": k2, "kappa_vulnerable_vs_rest_note": why2,
                    "label_counts_A": dict(Counter(a)), "label_counts_B": dict(Counter(b)),
                    "disagreements": [i for i, x, y in zip(ids, a, b) if x != y]}
    return res


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    pkg, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    try:
        res = agreement(pkg)
    except ValueError as e:
        sys.exit(f"refused: {e}")
    with open(out, "x") as fh:
        json.dump({"per_class": res, "package": str(pkg)}, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
