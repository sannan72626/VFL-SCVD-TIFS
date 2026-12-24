"""Family-, template- and input-disjoint manifests over function_graphs_v3 (Phase 2E).

    PYTHONPATH=<tree-sitter overlay> env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B \
        scripts/build_split_manifests_v3.py --out data/splits/fgat_v3

Inputs (all from data/function_graphs_v3): functions.json, label_ledger.json and
the stored graphs. fgat_v1 and fgat_v2 are not read for assignment or modified;
the fgat_v2 policy helpers are imported unchanged.

Policy (fixed before any model is trained on these splits; same as fgat_v2
except where marked v3):
  population   ledger rows with a supervised_label. Withheld rows (span and
               supporting members, unresolved, out_of_task, context_uncertain,
               requires_compiler_version, input_label_conflict) stay out and
               are counted (v3: the ledger, not the v2 status, decides).
  families     SolidiFI base contract N or the SmartBugs file, merged at clone
               Jaccard >= 0.70; computed over every ledger row so that withheld
               files can still bridge clone families (v3).
  units        injection template per class, or the SmartBugs family, merged
               through shared VF2-confirmed inputs.
  assignment   seeded candidate search (fgat_v2 search()); a positive is kept
               only where its family and unit fall in the same split.
  eval dedup   val and test keep one row per isomorphic input and drop any
               input or normalised function text already in train (test also
               against val) (v3: function text is enforced, not only reported).
  near dups    typed-WL label-set Jaccard to the nearest train input is
               reported per class, not enforced.
  sensitivity  the 241 requires_compiler_version sinks are re-run through the
               same policy as arithmetic positives (label if compiled pre-0.8);
               only counts are reported, no manifest is written for them.
  readiness    confirmatory_eligible is always false.

Writes (refuses a non-empty --out): train.json val.json test.json
client_train.json fltrust_root.json (empty) exclusions.json families.json
units.json near_duplicates.json split_report.json SHA256SUMS.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import dataset_v3 as D  # noqa: E402
from src import graph_v3 as G  # noqa: E402
from src import splits as S  # noqa: E402

_spec = importlib.util.spec_from_file_location("split_v2", ROOT / "scripts/build_split_manifests_v2.py")
V2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V2)

CLASSES, NAMES = V2.CLASSES, V2.NAMES
IDENTITY_KEYS = ("family_id", "family", "source_sha256", "unit", "template",
                 "exact_input_sha256", "model_input_sha256", "isomorphic_input",
                 "typed_wl_sha256", "function_text", "function_text_sha256")


def entry(r: dict) -> dict:
    return {"function_id": r["function_id"], "graph_path": r["graph_path"], "label": r["label"],
            "model_input_sha256": r["model_input_sha256"],
            "graph_file_sha256": r["graph_file_sha256"],
            "isomorphic_input": r["isomorphic_input"], "family_id": r["family_id"],
            "unit": r.get("unit"), "templates": r["templates"], "role": r["role"],
            "source_sha256": r["source_sha256"], "caveats": r["caveats"],
            "copies_in_split": r.get("copies_in_split", 1)}


def split_doc(name: str, rows: list[dict], meta: dict) -> dict:
    entries = [entry(r) for r in sorted(rows, key=lambda r: r["function_id"])]
    return {"split": name, **meta, "num_graphs": len(entries),
            "class_distribution": {NAMES[c]: sum(e["label"] == c for e in entries) for c in CLASSES},
            "manifest_sha256": D.manifest_sha256(entries), "entries": entries}


def plan(rows: list[dict], fam_map: dict[str, str], args, targets: dict) -> dict:
    """fgat_v2 assignment and v3 eval dedup over population rows (r['label'] set)."""
    for r in rows:
        r["status"] = "positive" if r["label"] > 0 else "negative"
        r["family_id"] = fam_map[r["family"]]
        r.pop("unit", None)
        r.pop("copies_in_split", None)
    units = V2.build_units(rows)
    for r in rows:
        r["unit"] = units.get(r["function_id"])

    fam_ids = sorted({r["family_id"] for r in rows})
    unit_ids = sorted(set(units.values()))
    fidx = {f: i for i, f in enumerate(fam_ids)}
    neg_fc = np.zeros((len(fam_ids), 4))
    pos_fu: Counter = Counter()
    by_unit = defaultdict(list)
    for r in rows:
        if r["label"] == 0:
            neg_fc[fidx[r["family_id"]], 0] += 1
        else:
            pos_fu[(r["family_id"], r["unit"], r["label"])] += 1
            by_unit[r["unit"]].append(r)
    unit_inputs = {}
    for u in unit_ids:
        labels = {r["label"] for r in by_unit[u]}
        assert len(labels) == 1, (u, labels)
        unit_inputs[u] = (labels.pop(), len({r["isomorphic_input"] for r in by_unit[u]}))

    fam_split, unit_split, search_meta = V2.search(
        fam_ids, unit_ids, neg_fc, dict(pos_fu), unit_inputs, targets,
        args.split_seed, args.candidates)

    excluded = []
    split_rows = {s: [] for s in S.SPLITS}
    for r in rows:
        s = fam_split[r["family_id"]]
        if r["unit"] and unit_split[r["unit"]] != s:
            excluded.append({"function_id": r["function_id"], "label": r["label"], "split": s,
                             "reason": f"unit_assigned_to_{unit_split[r['unit']]}"})
            continue
        split_rows[s].append(r)
    before = {s: V2.stats(rs) for s, rs in split_rows.items()}

    seen = {s: ({r["isomorphic_input"] for r in split_rows[s]},
                {r["function_text"] for r in split_rows[s]}) for s in ("train",)}
    for s, earlier in (("val", ("train",)), ("test", ("train", "val"))):
        keep: dict[str, dict] = {}
        texts: set[str] = set()
        for r in sorted(split_rows[s], key=lambda r: r["function_id"]):
            iso, txt = r["isomorphic_input"], r["function_text"]
            reason = None
            for e in earlier:
                if iso in seen[e][0]:
                    reason = f"isomorphic_input_in_{e}"
                elif txt in seen[e][1]:
                    reason = f"function_text_in_{e}"
                if reason:
                    break
            if reason is None and iso in keep:
                keep[iso]["copies_in_split"] = keep[iso].get("copies_in_split", 1) + 1
                reason = "duplicate_isomorphic_input_within_split"
            elif reason is None and txt in texts:
                reason = "duplicate_function_text_within_split"
            if reason:
                excluded.append({"function_id": r["function_id"], "label": r["label"],
                                 "split": s, "reason": reason})
                continue
            keep[iso] = r
            texts.add(txt)
        split_rows[s] = list(keep.values())
        seen[s] = (set(keep), texts)

    return {"split_rows": split_rows, "excluded": excluded, "fam_split": fam_split,
            "unit_split": unit_split, "unit_inputs": unit_inputs, "unit_ids": unit_ids,
            "search": search_meta, "before_eval_dedup": before}


def overlaps(split_rows: dict) -> dict:
    def keys(rs, k):
        if k == "template":
            return {t for r in rs for t in r["templates"]}
        return {r[k] for r in rs if r.get(k)}
    out = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        out[f"{a}|{b}"] = {k: len(keys(split_rows[a], k) & keys(split_rows[b], k))
                           for k in IDENTITY_KEYS}
    return out


def near_duplicates(split_rows: dict, thresholds=(0.8, 0.9)) -> tuple[dict, list]:
    """Typed-WL label-set Jaccard of each val/test input to its nearest train input."""
    reps = {}
    for rs in split_rows.values():
        for r in rs:
            reps.setdefault(r["isomorphic_input"], r)
    sets = {iso: D.wl_label_set(D.load_graph(ROOT / r["graph_path"], r["model_input_sha256"]))
            for iso, r in reps.items()}
    train = defaultdict(set)
    for r in split_rows["train"]:
        train[r["label"]].add(r["isomorphic_input"])
    train_all = sorted(set().union(*train.values()))
    train_label = {iso: c for c, isos in train.items() for iso in isos}

    def nearest(iso, pool):
        best, arg = 0.0, None
        a = sets[iso]
        for t in pool:
            b = sets[t]
            j = len(a & b) / len(a | b)
            if j > best:
                best, arg = j, t
        return best, arg

    rows, summary = [], {}
    for s in ("val", "test"):
        summary[s] = {}
        for c in CLASSES:
            vals_any, vals_same, other_class_nearest = [], [], 0
            for r in sorted((r for r in split_rows[s] if r["label"] == c),
                            key=lambda r: r["function_id"]):
                ja, ta = nearest(r["isomorphic_input"], train_all)
                js, ts = nearest(r["isomorphic_input"], sorted(train[c]))
                vals_any.append(ja)
                vals_same.append(js)
                other_class_nearest += train_label.get(ta) != c
                rows.append({"split": s, "function_id": r["function_id"], "label": c,
                             "nearest_train_jaccard": round(ja, 4),
                             "nearest_train_label": train_label.get(ta),
                             "nearest_same_class_train_jaccard": round(js, 4)})
            q = (lambda v: [round(float(x), 4) for x in np.quantile(v, [0, 0.5, 0.9, 1])]
                 if v else None)
            summary[s][NAMES[c]] = {
                "inputs": len(vals_any),
                **{f"nearest_train_ge_{t}": sum(v >= t for v in vals_any) for t in thresholds},
                **{f"nearest_same_class_ge_{t}": sum(v >= t for v in vals_same) for t in thresholds},
                "nearest_is_other_class": other_class_nearest,
                "nearest_train_quantiles_min_med_p90_max": q(vals_any),
                "nearest_same_class_quantiles_min_med_p90_max": q(vals_same)}
    return summary, rows


def eligibility(rows: list[dict]) -> dict:
    out = {}
    for c in CLASSES:
        rs = [r for r in rows if r["label"] == c]
        out[NAMES[c]] = {"rows": len(rs),
                         "distinct_isomorphic_inputs": len({r["isomorphic_input"] for r in rs}),
                         "distinct_function_texts": len({r["function_text"] for r in rs}),
                         "known_families": len({r["family"] for r in rs}),
                         "templates": len({t for r in rs for t in r["templates"]}),
                         "sources": len({r["source_sha256"] for r in rs})}
    return out


def blockers_for(test_stats: dict, req: dict) -> list[str]:
    out = []
    for c in (1, 2, 3):
        t = test_stats[NAMES[c]]
        if t["distinct_isomorphic_inputs"] < req["independent_test_positives_per_class"]:
            out.append(f"test has {t['distinct_isomorphic_inputs']} distinct {NAMES[c]} inputs "
                       f"from {t['units']} evidence unit(s); a +-0.10 95% CI on recall needs "
                       f"about {req['independent_test_positives_per_class']} independent positives")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", default="data/function_graphs_v3")
    ap.add_argument("--out", default="data/splits/fgat_v3")
    ap.add_argument("--split-seed", type=int, default=20261023)
    ap.add_argument("--candidates", type=int, default=5000)
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--clone-jaccard", type=float, default=S.CLONE_JACCARD)
    args = ap.parse_args()
    v3, out = ROOT / args.v3, ROOT / args.out
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite")

    functions = {f["function_id"]: f for f in json.loads((v3 / "functions.json").read_text())}
    ledger = json.loads((v3 / "label_ledger.json").read_text())
    build_info = json.loads((v3 / "build_info.json").read_text())
    if build_info.get("representation") not in (None, G.REPRESENTATION_VERSION):
        sys.exit(f"build representation {build_info.get('representation')} is not fgat-v3.0")
    all_rows = [{**functions[l["function_id"]], **l} for l in ledger]

    fam_map, fam_meta = V2.build_families(all_rows, args.clone_jaccard)
    targets = {"train": args.train, "val": args.val, "test": round(1 - args.train - args.val, 10)}

    population = [dict(r, label=r["supervised_label"]) for r in all_rows
                  if r["supervised_label"] is not None]
    withheld = [{"function_id": r["function_id"], "label": None, "split": None,
                 "reason": f"ledger_withheld:{r['withheld_reason']}",
                 "label_if_compiled_pre_0_8": r["label_if_compiled_pre_0_8"]}
                for r in all_rows if r["supervised_label"] is None]
    main_plan = plan(population, fam_map, args, targets)
    split_rows = main_plan["split_rows"]
    excluded = withheld + main_plan["excluded"]

    # sensitivity: version-ambiguous sinks as arithmetic positives (counts only)
    ambiguous = [r for r in all_rows if r["withheld_reason"] == "requires_compiler_version"]
    pop_inputs = defaultdict(set)
    for r in population:
        pop_inputs[r["isomorphic_input"]].add(r["supervised_label"])
    amb_conflicts = [r["function_id"] for r in ambiguous
                     if pop_inputs.get(r["isomorphic_input"], set()) - {r["label_if_compiled_pre_0_8"]}]
    sens_pop = [dict(r, label=r["supervised_label"]) for r in all_rows
                if r["supervised_label"] is not None] + \
               [dict(r, label=r["label_if_compiled_pre_0_8"]) for r in ambiguous
                if r["function_id"] not in amb_conflicts]
    sens_plan = plan(sens_pop, fam_map, args, targets)

    req = V2.required_independent_positives(0.10, targets["test"])
    test_stats = V2.stats(split_rows["test"])
    blockers = blockers_for(test_stats, req) + [
        "negative class is 'no known bug in the benchmark records', not verified secure; "
        "SolidiFI base functions recur in all seven variants of each family",
        "all positives are SolidiFI template injections or SmartBugs-curated annotations; "
        "no independent (non-benchmark) evidence source exists in the repository"]

    near_summary, near_rows = near_duplicates(split_rows)

    meta = {"split_seed": args.split_seed, "split_dir_version": "fgat_v3",
            "representation": G.REPRESENTATION_VERSION, "storage_format": D.STORAGE_FORMAT,
            "source": str(Path(args.v3)), "confirmatory_eligible": False}
    docs = {s: split_doc(s, split_rows[s], meta) for s in S.SPLITS}
    docs["client_train"] = split_doc("client_train", split_rows["train"], meta)
    docs["fltrust_root"] = {**split_doc("fltrust_root", [], meta),
                            "note": "not built: FLTrust remains blocked (src/modes.py)"}

    def unit_summary(p):
        return {NAMES[c]: {"units": sum(p["unit_inputs"][u][0] == c for u in p["unit_ids"]),
                           "distinct_inputs": sum(p["unit_inputs"][u][1] for u in p["unit_ids"]
                                                  if p["unit_inputs"][u][0] == c),
                           "by_split": {s: sum(p["unit_inputs"][u][0] == c and p["unit_split"][u] == s
                                               for u in p["unit_ids"]) for s in S.SPLITS}}
                for c in (1, 2, 3)}

    def exclusion_counts(xs):
        key = lambda x: f"{x['split']}:{x['reason']}"  # noqa: E731
        return {k: dict(Counter(NAMES.get(x["label"], "withheld") for x in xs if key(x) == k))
                for k in sorted({key(x) for x in xs})}

    sens_test = V2.stats(sens_plan["split_rows"]["test"])
    report = {
        "generated_by": "scripts/build_split_manifests_v3.py",
        "git_head": V2.git_head(), "python": platform.python_version(), "torch": torch.__version__,
        "args": vars(args),
        "inputs_sha256": {n: hashlib.sha256((v3 / n).read_bytes()).hexdigest()
                          for n in ("functions.json", "label_ledger.json", "build_info.json")},
        "readiness": {"confirmatory_eligible": False, "status": "exploratory_only",
                      "blockers": blockers},
        "population": {"ledger_rows": len(all_rows), "supervised": len(population),
                       "withheld": dict(Counter(r["withheld_reason"].split(":")[0]
                                                for r in all_rows if r["withheld_reason"]))},
        "eligibility": {"without_version_ambiguous": eligibility(population),
                        "with_version_ambiguous_as_arithmetic": eligibility(sens_pop),
                        "version_ambiguous_rows": len(ambiguous),
                        "version_ambiguous_input_conflicts": amb_conflicts},
        "families": {k: v for k, v in fam_meta.items() if k != "merge_edges"},
        "family_merges": len(fam_meta["merge_edges"]),
        "units": unit_summary(main_plan),
        "split_search": {**main_plan["search"], "targets": targets},
        "assigned_families": {s: sum(v == s for v in main_plan["fam_split"].values())
                              for s in S.SPLITS},
        "before_eval_dedup": main_plan["before_eval_dedup"],
        "splits": {s: {**V2.stats(split_rows[s]), "manifest_sha256": docs[s]["manifest_sha256"]}
                   for s in S.SPLITS},
        "exclusions": exclusion_counts(excluded),
        "overlap_checks": overlaps(split_rows),
        "overlap_notes": [
            "family, family_id, source_sha256, unit, template, exact/model/isomorphic input and "
            "function_text overlaps are enforced to 0.",
            "typed_wl_sha256 equality coincides with VF2 isomorphism on this corpus; "
            "near-duplicates below isomorphism are in near_duplicates.json (not enforced).",
        ],
        "near_duplicates": near_summary,
        "sensitivity_with_version_ambiguous": {
            "note": "same policy and seed with the requires_compiler_version sinks labelled "
                    "arithmetic as if compiled pre-0.8; no manifest written",
            "units": unit_summary(sens_plan),
            "search": sens_plan["search"],
            "splits": {s: V2.stats(rs) for s, rs in sens_plan["split_rows"].items()},
            "overlap_checks": overlaps(sens_plan["split_rows"]),
            "blockers": blockers_for(sens_test, req)},
        "required_additional_data": req,
    }

    out.mkdir(parents=True, exist_ok=True)

    def dump(name, obj, indent=1):
        with open(out / name, "x") as f:
            json.dump(obj, f, indent=indent)

    for s, d in docs.items():
        dump(f"{s}.json", d)
    dump("exclusions.json", excluded, indent=None)
    dump("families.json", {**fam_meta, "known_to_family": fam_map})
    dump("units.json", {u: {"class": NAMES[main_plan["unit_inputs"][u][0]],
                            "split": main_plan["unit_split"][u],
                            "distinct_inputs": main_plan["unit_inputs"][u][1],
                            "members": sorted({k for r in population if r.get("unit") == u
                                               for k in (r["templates"] or [r["family"]])})}
                        for u in main_plan["unit_ids"]})
    dump("near_duplicates.json", near_rows, indent=None)
    dump("split_report.json", report)
    sums = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                   for p in sorted(out.glob("*.json")))
    with open(out / "SHA256SUMS", "x") as f:
        f.write(sums)
    print(json.dumps({k: report[k] for k in ("population", "units", "splits", "exclusions",
                                             "overlap_checks", "near_duplicates", "readiness")},
                     indent=1))


if __name__ == "__main__":
    main()
