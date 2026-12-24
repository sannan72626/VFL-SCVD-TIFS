"""Family- and template-disjoint manifests over function_graphs_v2 (Phase 2B).

    env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B scripts/build_split_manifests_v2.py \
        --out data/splits/fgat_v2

Inputs (all from data/function_graphs_v2): functions.json, label_ledger.json,
model_inputs.json (scripts/assess_duplicates_v2.py). fgat_v1 is not read or
modified.

Policy, fixed before any model is trained on these splits:
  population   ledger status positive or negative only; out_of_task and
               unresolved functions are excluded and counted.
  families     SolidiFI base contract N (all seven variants) or the SmartBugs
               file, merged when their normalised non-injected source lines are
               near-clones (Jaccard >= 0.70, as in fgat_v1).
  units        a positive's evidence unit is its injection template. Templates
               that share a VF2-confirmed model input or occur in one function
               are merged; a SmartBugs positive's unit is its own family (merged
               with any template whose input it shares).
  assignment   families and units are each assigned whole to train/val/test by a
               seeded candidate search on label counts only (never on model
               scores). A negative is kept in its family's split; a positive is
               kept only where its family and its unit are in the same split.
  eval dedup   val and test keep one row per VF2-confirmed model input
               (isomorphic_input); an input already in train (or, for test, in
               val) is excluded. Train keeps every row; distinct counts are
               reported alongside.
  readiness    confirmatory_eligible is always false here: the feasibility
               section states why and how much independent data is missing.

Writes (refuses to overwrite --out): train.json val.json test.json
client_train.json fltrust_root.json (empty; FLTrust stays blocked)
exclusions.json families.json units.json split_report.json.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import splits as S  # noqa: E402

CLASSES = (0, 1, 2, 3)
NAMES = {0: "no_known_bug", 1: "reentrancy", 2: "arithmetic", 3: "timestamp"}


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def build_families(rows: list[dict], threshold: float) -> tuple[dict[str, str], dict]:
    known = sorted({r["family"] for r in rows})
    lines = {}
    for kf in known:
        if kf.startswith("solidifi_base_"):
            lines[kf] = S.solidifi_base_lines(int(kf.rsplit("_", 1)[1]))["lines"]
        else:
            path = next(r["path"] for r in rows if r["family"] == kf)
            lines[kf] = set(S.normalised_lines((ROOT / path).read_text(errors="replace")))
    mapping, edges = S.merge_clone_families(lines, threshold)
    return mapping, {"clone_jaccard_threshold": threshold, "known_families": len(known),
                     "families": len(set(mapping.values())), "merge_edges": edges}


def build_units(rows: list[dict]) -> dict[str, str]:
    """function_id -> evidence unit for every positive row."""
    def key(r):
        if r["templates"]:
            return [f"tmpl:{r['label']}:{t}" for t in r["templates"]]
        return [f"sb:{r['family']}"]
    pos = [r for r in rows if r["status"] == "positive"]
    uf = S.UnionFind({k for r in pos for k in key(r)})
    by_input = defaultdict(list)
    for r in pos:
        ks = key(r)
        for k in ks[1:]:
            uf.union(ks[0], k)
        by_input[r["isomorphic_input"]].append(ks[0])
    for ks in by_input.values():
        for k in ks[1:]:
            uf.union(ks[0], k)
    return {r["function_id"]: "unit:" + uf.find(key(r)[0]) for r in pos}


def search(fam_ids, unit_ids, neg_fc, pos_fu, unit_inputs, targets, seed, candidates):
    """Seeded candidate search over (family, unit) assignments on label counts.

    neg_fc   families x classes   negative rows per family
    pos_fu   (family, unit, class) -> positive rows
    unit_inputs  unit -> (class, distinct inputs)
    Cost = deviation of each split's share of retained rows (per class) and of
    distinct unit inputs (per positive class) from the target fractions.
    """
    rng = random.Random(seed)
    tgt = np.array([targets[s] for s in S.SPLITS])
    pf = np.array([fam_ids.index(f) for f, _, _ in pos_fu])
    pu = np.array([unit_ids.index(u) for _, u, _ in pos_fu])
    pc = np.array([c for _, _, c in pos_fu])
    pn = np.array(list(pos_fu.values()), dtype=float)
    uc = np.array([unit_inputs[u][0] for u in unit_ids])
    un = np.array([unit_inputs[u][1] for u in unit_ids], dtype=float)

    def cut(n, weights):
        order = list(range(n))
        rng.shuffle(order)
        w = weights[order]
        cum = (np.cumsum(w) - w / 2) / max(w.sum(), 1e-9)
        a = np.empty(n, dtype=int)
        a[order] = np.where(cum < tgt[0], 0, np.where(cum < tgt[0] + tgt[1], 1, 2))
        return a

    best = None
    fam_w = neg_fc.sum(axis=1) + 1
    for k in range(candidates):
        fa = cut(len(fam_ids), fam_w)
        ua = np.empty(len(unit_ids), dtype=int)
        for c in (1, 2, 3):          # units are cut per class
            idx = np.where(uc == c)[0]
            sub = cut(len(idx), un[idx])
            ua[idx] = sub
        kept = np.zeros((3, 4))
        for s in range(3):
            kept[s, 0] = neg_fc[fa == s, 0].sum()
        keep = fa[pf] == ua[pu]
        np.add.at(kept, (fa[pf][keep], pc[keep]), pn[keep])
        uni = np.zeros((3, 4))
        np.add.at(uni, (ua, uc), un)
        if (kept[1:] <= 0).any() or (uni[1:, 1:] <= 0).any():
            continue
        cost = float(np.abs(kept / kept.sum(axis=0) - tgt[:, None]).sum()
                     + np.abs(uni[:, 1:] / uni[:, 1:].sum(axis=0) - tgt[:, None]).sum())
        if best is None or cost < best[0]:
            best = (cost, fa.copy(), ua.copy(), k)
    if best is None:
        raise RuntimeError("no candidate keeps every class in val and test")
    cost, fa, ua, k = best
    return ({f: S.SPLITS[a] for f, a in zip(fam_ids, fa)},
            {u: S.SPLITS[a] for u, a in zip(unit_ids, ua)},
            {"candidate": k, "cost": round(cost, 6), "candidates": candidates, "seed": seed})


def entry(r: dict) -> dict:
    return {"graph_id": r["graph_path"], "label": r["label"], "family_id": r["family_id"],
            "function_id": r["function_id"], "source_sha256": r["source_sha256"],
            "content_sha256": r["content_sha256"], "isomorphic_input": r["isomorphic_input"],
            "unit": r.get("unit"), "copies_in_split": r.get("copies_in_split", 1)}


def split_doc(name: str, rows: list[dict], meta: dict) -> dict:
    entries = [entry(r) for r in sorted(rows, key=lambda r: r["function_id"])]
    return {"split": name, **meta, "num_graphs": len(entries),
            "class_distribution": {NAMES[c]: sum(e["label"] == c for e in entries) for c in CLASSES},
            "manifest_sha256": S.manifest_hash(entries), "entries": entries}


def stats(rows: list[dict]) -> dict:
    out = {}
    for c in CLASSES:
        rs = [r for r in rows if r["label"] == c]
        out[NAMES[c]] = {
            "rows": len(rs),
            "distinct_isomorphic_inputs": len({r["isomorphic_input"] for r in rs}),
            "families": len({r["family_id"] for r in rs}),
            "units": len({r["unit"] for r in rs if r.get("unit")}),
            "truncated": sum(r["truncated"] for r in rs),
        }
    return out


def required_independent_positives(half_width: float, test_fraction: float) -> dict:
    """Independent positives per class for a 95% CI on recall of +-half_width (p = 0.5)."""
    n_test = math.ceil(1.96 ** 2 * 0.25 / half_width ** 2)
    return {"ci_half_width": half_width, "test_fraction": test_fraction,
            "independent_test_positives_per_class": n_test,
            "independent_positives_per_class_total": math.ceil(n_test / test_fraction)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", default="data/function_graphs_v2")
    ap.add_argument("--out", default="data/splits/fgat_v2")
    ap.add_argument("--split-seed", type=int, default=20261023)   # the fgat_v1 seed
    ap.add_argument("--candidates", type=int, default=5000)
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--clone-jaccard", type=float, default=S.CLONE_JACCARD)
    args = ap.parse_args()
    v2, out = ROOT / args.v2, ROOT / args.out
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite")

    functions = {f["function_id"]: f for f in json.loads((v2 / "functions.json").read_text())}
    ledger = json.loads((v2 / "label_ledger.json").read_text())
    mi = json.loads((v2 / "model_inputs.json").read_text())["functions"]
    rows = [{**functions[l["function_id"]], **l, **mi[l["function_id"]]} for l in ledger]

    excluded = [{"function_id": r["function_id"], "status": r["status"], "label": None,
                 "split": None, "reason": f"ledger_{r['status']}: {r['reason']}"}
                for r in rows if r["status"] not in ("positive", "negative")]
    usable = [r for r in rows if r["status"] in ("positive", "negative")]

    fam_map, fam_meta = build_families(usable, args.clone_jaccard)
    units = build_units(usable)
    for r in usable:
        r["family_id"] = fam_map[r["family"]]
        r["unit"] = units.get(r["function_id"])

    fam_ids = sorted({r["family_id"] for r in usable})
    unit_ids = sorted(set(units.values()))
    neg_fc = np.zeros((len(fam_ids), 4))
    pos_fu: Counter = Counter()
    unit_inputs: dict[str, tuple[int, int]] = {}
    for r in usable:
        if r["label"] == 0:
            neg_fc[fam_ids.index(r["family_id"]), 0] += 1
        else:
            pos_fu[(r["family_id"], r["unit"], r["label"])] += 1
    for u in unit_ids:
        rs = [r for r in usable if r["unit"] == u]
        labels = {r["label"] for r in rs}
        assert len(labels) == 1, (u, labels)   # input-label conflicts were quarantined
        unit_inputs[u] = (labels.pop(), len({r["isomorphic_input"] for r in rs}))

    targets = {"train": args.train, "val": args.val, "test": 1 - args.train - args.val}
    fam_split, unit_split, search_meta = search(
        fam_ids, unit_ids, neg_fc, dict(pos_fu), unit_inputs, targets,
        args.split_seed, args.candidates)

    split_rows = {s: [] for s in S.SPLITS}
    for r in usable:
        s = fam_split[r["family_id"]]
        if r["unit"] and unit_split[r["unit"]] != s:
            excluded.append({"function_id": r["function_id"], "status": r["status"],
                             "label": r["label"], "split": s,
                             "reason": f"unit_assigned_to_{unit_split[r['unit']]}"})
            continue
        split_rows[s].append(r)
    train_before_dedup = {s: stats(rs) for s, rs in split_rows.items()}

    seen: set[str] = {r["isomorphic_input"] for r in split_rows["train"]}
    for s in ("val", "test"):
        keep: dict[str, dict] = {}
        for r in sorted(split_rows[s], key=lambda r: r["function_id"]):
            iso = r["isomorphic_input"]
            if iso in seen:
                reason = "model_input_in_train" if s == "val" or iso in {
                    x["isomorphic_input"] for x in split_rows["train"]} else "model_input_in_val"
            elif iso in keep:
                keep[iso]["copies_in_split"] = keep[iso].get("copies_in_split", 1) + 1
                reason = "duplicate_model_input_within_split"
            else:
                keep[iso] = r
                continue
            excluded.append({"function_id": r["function_id"], "status": r["status"],
                             "label": r["label"], "split": s, "reason": reason})
        split_rows[s] = list(keep.values())
        seen |= set(keep)

    tr, va, te = split_rows["train"], split_rows["val"], split_rows["test"]

    def overlap(ra, rb, key):
        return len({r[key] for r in ra if r.get(key)} & {r[key] for r in rb if r.get(key)})

    overlaps = {f"{a}|{b}": {k: overlap(ra, rb, k) for k in (
                    "family_id", "family", "source_sha256", "content_sha256",
                    "canonical_model_input_sha256", "isomorphic_input", "unit",
                    "wl_input", "function_text")}
                for a, b, ra, rb in (("train", "val", tr, va), ("train", "test", tr, te),
                                     ("val", "test", va, te))}

    test_stats = stats(te)
    req = required_independent_positives(0.10, targets["test"])
    blockers = []
    for c in (1, 2, 3):
        t = test_stats[NAMES[c]]
        if t["distinct_isomorphic_inputs"] < req["independent_test_positives_per_class"]:
            blockers.append(
                f"test has {t['distinct_isomorphic_inputs']} distinct {NAMES[c]} model inputs from "
                f"{t['units']} evidence unit(s); a +-0.10 95% CI on recall needs about "
                f"{req['independent_test_positives_per_class']} independent positives")
    blockers.append("negative class is 'no known bug in the benchmark records', not verified "
                    "secure; base SolidiFI functions recur in all seven variants of each family")

    meta = {"split_seed": args.split_seed, "split_dir_version": "fgat_v2",
            "source": str(Path(args.v2)), "confirmatory_eligible": False}
    docs = {s: split_doc(s, split_rows[s], meta) for s in S.SPLITS}
    docs["client_train"] = split_doc("client_train", tr, meta)
    docs["fltrust_root"] = {**split_doc("fltrust_root", [], meta),
                            "note": "not built: FLTrust remains blocked (src/modes.py)"}

    report = {
        "generated_by": "scripts/build_split_manifests_v2.py",
        "git_head": git_head(), "python": platform.python_version(), "torch": torch.__version__,
        "args": vars(args),
        "readiness": {"confirmatory_eligible": False, "status": "exploratory_only",
                      "blockers": blockers},
        "population": {"ledger_rows": len(rows), "usable": len(usable),
                       "excluded_by_ledger": dict(Counter(r["status"] for r in rows
                                                          if r["status"] not in ("positive", "negative")))},
        "families": {k: v for k, v in fam_meta.items() if k != "merge_edges"},
        "family_merges": len(fam_meta["merge_edges"]),
        "units": {NAMES[c]: {"units": sum(unit_inputs[u][0] == c for u in unit_ids),
                             "distinct_inputs": sum(unit_inputs[u][1] for u in unit_ids
                                                    if unit_inputs[u][0] == c)}
                  for c in (1, 2, 3)},
        "split_search": {**search_meta, "targets": targets},
        "assigned": {s: {"families": sum(v == s for v in fam_split.values()),
                         "units": {NAMES[c]: sorted(u for u in unit_ids if unit_split[u] == s
                                                    and unit_inputs[u][0] == c)
                                   for c in (1, 2, 3)}}
                     for s in S.SPLITS},
        "before_eval_dedup": train_before_dedup,
        "splits": {s: {**stats(split_rows[s]), "manifest_sha256": docs[s]["manifest_sha256"]}
                   for s in S.SPLITS},
        "exclusions": dict(Counter(f"{x['split']}:{x['reason'].split(':')[0]}" for x in excluded)),
        "exclusions_by_class": {
            k: dict(Counter(NAMES.get(x["label"], "none") for x in excluded
                            if f"{x['split']}:{x['reason'].split(':')[0]}" == k))
            for k in sorted({f"{x['split']}:{x['reason'].split(':')[0]}" for x in excluded})},
        "overlap_checks": overlaps,
        "overlap_notes": [
            "family, family_id, source_sha256, unit and isomorphic_input overlaps must be 0 "
            "(enforced); content/canonical overlaps are implied by isomorphic_input.",
            "wl_input and function_text overlaps are near-duplicate signals that are reported, "
            "not enforced; a zero does not prove independence.",
        ],
        "required_additional_data": req,
    }

    out.mkdir(parents=True, exist_ok=True)

    def dump(name, obj, indent=1):
        with open(out / name, "w") as f:
            json.dump(obj, f, indent=indent)

    for s, d in docs.items():
        dump(f"{s}.json", d)
    dump("exclusions.json", excluded, indent=None)
    dump("families.json", {**fam_meta, "known_to_family": fam_map})
    dump("units.json", {u: {"class": NAMES[unit_inputs[u][0]], "split": unit_split[u],
                            "distinct_inputs": unit_inputs[u][1],
                            "members": sorted({k for r in usable if r["unit"] == u
                                               for k in (r["templates"] or [r["family"]])})}
                        for u in unit_ids})
    dump("split_report.json", report)
    print(json.dumps({k: report[k] for k in ("units", "splits", "exclusions", "overlap_checks",
                                             "readiness")}, indent=1))


if __name__ == "__main__":
    main()
