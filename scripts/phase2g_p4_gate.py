"""P4 calibration gate: per-class agreement of two independent human annotators.

    env -u PURECHAIN_PRIVATE_KEY python3 -I -B scripts/phase2g_p4_gate.py \
        <items.csv> <annotations_A.csv> <annotations_B.csv> <out_dir> [<clusters.csv>]

Uses cohen_kappa and read_labels from scripts/phase2f_annotation_kappa.py
(unchanged), so blank, unknown or mismatched labels are refused; a refusal is
reported as P4 BLOCKED and nothing is written. Byte-identical A/B files are
refused as not independent.

Gate (PHASE2C_FEASIBILITY.md section 5.5, predeclared, not configurable): for every
question class, Cohen's kappa over the three labels AND kappa for VULNERABLE vs
the rest must both be defined and >= KAPPA_MIN = 0.70. Phase 2F's 0.60 is
withdrawn. Reported alongside, never used to pass the gate: raw agreement,
PABAK, per-annotator UNDETERMINABLE rate, the adjudication (disagreement) rate,
sink-line overlap on items both call VULNERABLE, and 95% percentile bootstrap
intervals over items and, if <clusters.csv> (item_id,cluster) is given, over
clusters. Writes <out_dir>/p4_agreement.json and <out_dir>/ADJUDICATION_SHEET.csv
(both labels; adjudicated_label and post_unblinding_label blank) and refuses to
overwrite either.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("p2f_kappa", ROOT / "scripts" / "phase2f_annotation_kappa.py")
p2f = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p2f)

KAPPA_MIN = 0.70
BOOTSTRAP = 2000
SEED = "phase2g-p4-gate"


def pabak(a: list[str], b: list[str], k: int) -> float:
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    return (k * po - 1) / (k - 1)


def binary(xs: list[str]) -> list[str]:
    return ["V" if x == "VULNERABLE" else "R" for x in xs]


def sink_lines(s: str) -> set[int]:
    out = set()
    for part in (s or "").replace(";", ",").split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            if lo.strip().isdigit() and hi.strip().isdigit():
                out |= set(range(int(lo), int(hi) + 1))
        elif part.isdigit():
            out.add(int(part))
    return out


def bootstrap(groups: list[list[int]], a: list[str], b: list[str], rng: random.Random) -> dict:
    """Percentile 95% interval of both kappas, resampling the given groups of item indices."""
    k3s, k2s, undefined = [], [], 0
    for _ in range(BOOTSTRAP):
        idx = [i for g in (rng.choice(groups) for _ in groups) for i in g]
        sa, sb = [a[i] for i in idx], [b[i] for i in idx]
        k3, _ = p2f.cohen_kappa(sa, sb)
        k2, _ = p2f.cohen_kappa(binary(sa), binary(sb))
        if k3 is None or k2 is None:
            undefined += 1
            continue
        k3s.append(k3)
        k2s.append(k2)

    def ci(v: list[float]) -> list[float] | None:
        if not v:
            return None
        v = sorted(v)
        return [v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]]

    return {"kappa_3label_95ci": ci(k3s), "kappa_vulnerable_vs_rest_95ci": ci(k2s),
            "resamples": BOOTSTRAP, "resamples_with_undefined_kappa": undefined, "groups": len(groups)}


def evaluate(items_csv: Path, a_csv: Path, b_csv: Path, clusters_csv: Path | None = None) -> tuple[dict, list]:
    with open(items_csv, newline="") as fh:
        items = {r["item_id"]: r["question"] for r in csv.DictReader(fh)}
    if a_csv.read_bytes() == b_csv.read_bytes():
        raise ValueError("annotation files are byte-identical; not independent")
    la, lb = p2f.read_labels(a_csv, items), p2f.read_labels(b_csv, items)
    with open(a_csv, newline="") as fh:
        ra = {r["item_id"]: r for r in csv.DictReader(fh)}
    with open(b_csv, newline="") as fh:
        rb = {r["item_id"]: r for r in csv.DictReader(fh)}
    clusters = None
    if clusters_csv is not None:
        with open(clusters_csv, newline="") as fh:
            clusters = {r["item_id"]: r["cluster"] for r in csv.DictReader(fh)}
        if set(clusters) != set(items):
            raise ValueError("clusters file does not cover exactly the items")
    rng = random.Random(SEED)
    per_class, sheet = {}, []
    for cls in sorted(set(items.values())):
        ids = sorted(i for i, c in items.items() if c == cls)
        a, b = [la[i] for i in ids], [lb[i] for i in ids]
        k3, why3 = p2f.cohen_kappa(a, b)
        k2, why2 = p2f.cohen_kappa(binary(a), binary(b))
        dis = [i for i, x, y in zip(ids, a, b) if x != y]
        both_v = [i for i, x, y in zip(ids, a, b) if x == y == "VULNERABLE"]
        jacc = []
        for i in both_v:
            sa, sb = sink_lines(ra[i].get("sink_lines", "")), sink_lines(rb[i].get("sink_lines", ""))
            if sa or sb:
                jacc.append(len(sa & sb) / len(sa | sb))
        res = {"n": len(ids), "raw_agreement": 1 - len(dis) / len(ids),
               "kappa_3label": k3, "kappa_3label_note": why3,
               "kappa_vulnerable_vs_rest": k2, "kappa_vulnerable_vs_rest_note": why2,
               "pabak_3label": pabak(a, b, 3), "pabak_vulnerable_vs_rest": pabak(binary(a), binary(b), 2),
               "undeterminable_rate_A": a.count("UNDETERMINABLE") / len(a),
               "undeterminable_rate_B": b.count("UNDETERMINABLE") / len(b),
               "adjudication_rate": len(dis) / len(ids),
               "sink_line_jaccard_on_agreed_vulnerable": {
                   "items_both_vulnerable": len(both_v), "items_with_sink_lines": len(jacc),
                   "mean": sum(jacc) / len(jacc) if jacc else None,
                   "share_with_any_overlap": sum(j > 0 for j in jacc) / len(jacc) if jacc else None},
               "label_counts_A": {l: a.count(l) for l in p2f.LABELS},
               "label_counts_B": {l: b.count(l) for l in p2f.LABELS},
               "disagreements": dis,
               "bootstrap_items": bootstrap([[i] for i in range(len(ids))], a, b, rng)}
        if clusters is not None:
            groups: dict[str, list[int]] = {}
            for n, i in enumerate(ids):
                groups.setdefault(clusters[i], []).append(n)
            res["bootstrap_clusters"] = bootstrap([groups[g] for g in sorted(groups)], a, b, rng)
        res["gate_pass"] = k3 is not None and k2 is not None and k3 >= KAPPA_MIN and k2 >= KAPPA_MIN
        per_class[cls] = res
        sheet += [{"item_id": i, "question": cls, "label_A": la[i], "label_B": lb[i],
                   "sink_lines_A": ra[i].get("sink_lines", ""), "sink_lines_B": rb[i].get("sink_lines", ""),
                   "rationale_A": ra[i].get("rationale", ""), "rationale_B": rb[i].get("rationale", ""),
                   "adjudicated_label": "", "adjudicated_sink_lines": "", "adjudicator_rationale": "",
                   "post_unblinding_label": "", "post_unblinding_evidence": ""}
                  for i in dis]
    out = {"kappa_min_per_class": KAPPA_MIN, "per_class": per_class,
           "p4_gate": "PASS" if all(r["gate_pass"] for r in per_class.values()) else
           "FAIL: revise guidelines and recalibrate on fresh items (PHASE2C_FEASIBILITY.md section 5.5)"}
    return out, sheet


def main() -> None:
    if len(sys.argv) not in (5, 6):
        sys.exit(__doc__)
    items_csv, a_csv, b_csv, out_dir = (Path(x) for x in sys.argv[1:5])
    clusters_csv = Path(sys.argv[5]) if len(sys.argv) == 6 else None
    j, s = out_dir / "p4_agreement.json", out_dir / "ADJUDICATION_SHEET.csv"
    if j.exists() or s.exists():
        sys.exit(f"{j} or {s} exists; refusing to overwrite")
    try:
        out, sheet = evaluate(items_csv, a_csv, b_csv, clusters_csv)
    except ValueError as e:
        sys.exit(f"P4 BLOCKED: {e}")
    out["inputs"] = {"items": str(items_csv), "A": str(a_csv), "B": str(b_csv),
                     "clusters": str(clusters_csv) if clusters_csv else None}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(j, "x") as fh:
        json.dump(out, fh, indent=1)
    with open(s, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["item_id", "question", "label_A", "label_B", "sink_lines_A",
                                           "sink_lines_B", "rationale_A", "rationale_B", "adjudicated_label",
                                           "adjudicated_sink_lines", "adjudicator_rationale",
                                           "post_unblinding_label", "post_unblinding_evidence"])
        w.writeheader()
        w.writerows(sheet)
    print(json.dumps({c: {k: r[k] for k in ("n", "kappa_3label", "kappa_vulnerable_vs_rest", "gate_pass")}
                      for c, r in out["per_class"].items()}, indent=1), out["p4_gate"])


if __name__ == "__main__":
    main()
