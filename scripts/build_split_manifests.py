"""Build fixed, leakage-controlled train/val/test manifests for FunctionGAT.

    .venv/bin/python scripts/build_split_manifests.py --out data/splits/fgat_v1

Writes (refuses to overwrite an existing --out):
  graph_inventory.json   one record per graph: function, source, family, hashes
  families.json          known families, near-clone merges, family members
  train.json val.json test.json   fixed split manifests with manifest_sha256
  fltrust_root.json      family-disjoint root pool carved out of train
  client_train.json      train minus the root pool (what clients may use)
  exclusions.json        graphs removed from an eval split, with reason
  split_report.json      counts, class distributions, overlap checks, hashes

See src/splits.py for the policy. The split seed fixes test membership; it is
independent of training seeds.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import splits as S  # noqa: E402


def rel(p: Path | str | None) -> str | None:
    if p is None:
        return None
    return str(Path(p).resolve().relative_to(ROOT))


def build_inventory(manifest: list[dict]) -> tuple[list[dict], dict]:
    records, unresolved = [], defaultdict(list)
    tensor_keys: Counter = Counter()
    src_hash_cache: dict[str, str] = {}
    src_text_cache: dict[str, str] = {}
    for i, e in enumerate(manifest):
        if i % 2000 == 0:
            print(f"  inventory {i}/{len(manifest)}", flush=True)
        path = Path(e["path"])
        graph_id = rel(path) if path.is_absolute() else e["path"]
        original_label = int(e.get("original_label", e["label"]))
        src = S.resolve_source(e["contract_stem"], original_label)
        sp, nominal = src["source_path"], src["nominal_source_path"]
        for p in (sp, nominal):
            if p is not None and str(p) not in src_hash_cache:
                src_hash_cache[str(p)] = S.file_sha256(p)
                src_text_cache[str(p)] = p.read_text(errors="replace")
        found = S.function_in_source(e.get("function_name", ""), src_text_cache[str(sp)]) if sp else None
        if sp is None:
            unresolved["source_path"].append(graph_id)
        elif found is False:
            unresolved["function_not_in_parsed_source"].append(graph_id)
        rec = {
            "graph_id": graph_id,
            "manifest_index": i,
            "label": int(e["label"]),
            "original_label": original_label,
            "function_name": e.get("function_name", ""),
            "contract_stem": e["contract_stem"],
            "dataset": src["dataset"],
            "bug_category": src["bug_category"],
            "nominal_source_path": rel(nominal),
            "source_path": rel(sp),
            "source_sha256": src_hash_cache.get(str(sp)) if sp else None,
            "function_in_source": found,
            "known_family": src["known_family"],
        }
        if not path.is_file():
            unresolved["graph_file"].append(graph_id)
            records.append(rec)
            continue
        data = torch.load(path, weights_only=False)
        tensor_keys.update(sorted(S.graph_tensors(data)))
        rec.update({
            "graph_file_sha256": S.file_sha256(path),
            "content_sha256": S.graph_content_hash(data),
            "wl_sha256": S.graph_wl_hash(data),
            "num_nodes": int(data.num_nodes),
            "num_edges": int(data.edge_index.shape[1]),
            "stored_y": int(data.y.view(-1)[0]) if getattr(data, "y", None) is not None else None,
        })
        records.append(rec)
    return records, {"unresolved": {k: v for k, v in unresolved.items()},
                     "tensor_keys": dict(tensor_keys)}


def build_families(records: list[dict], threshold: float) -> tuple[dict[str, str], dict]:
    known = sorted({r["known_family"] for r in records if r["known_family"]})
    base_lines, variant_check = {}, {}
    for kf in known:
        if kf.startswith("solidifi_base_"):
            info = S.solidifi_base_lines(int(kf.rsplit("_", 1)[1]))
            base_lines[kf] = info["lines"]
            variant_check[kf] = {
                "num_variants": info["num_variants"],
                "variants_identical_after_stripping_buglog": info["variants_identical"],
                "variant_core_jaccard": round(info["variant_jaccard"], 4),
            }
        else:
            sp = next(r["source_path"] for r in records if r["known_family"] == kf)
            base_lines[kf] = set(S.normalised_lines((ROOT / sp).read_text(errors="replace")))
    mapping, edges = S.merge_clone_families(base_lines, threshold)
    sensitivity = {}
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        m, _ = S.merge_clone_families(base_lines, t)
        sensitivity[str(t)] = len(set(m.values()))
    return mapping, {
        "clone_jaccard_threshold": threshold,
        "num_known_families": len(known),
        "num_families": len(set(mapping.values())),
        "families_by_threshold": sensitivity,
        "merge_edges": edges,
        "solidifi_variant_check": variant_check,
        "known_to_family": mapping,
    }


def copy_label_agreement(records: list[dict]) -> dict[str, int]:
    """Label of each misattributed copy vs the same function in the canonical stem."""
    canon = {}
    for r in records:
        if r["source_path"] and r["source_path"] == r["nominal_source_path"]:
            canon[(r["source_path"], Path(r["graph_id"]).stem[len(r["contract_stem"]):])] = r["label"]
    out: Counter = Counter()
    for r in records:
        if r["source_path"] and r["source_path"] != r["nominal_source_path"]:
            c = canon.get((r["source_path"], Path(r["graph_id"]).stem[len(r["contract_stem"]):]))
            out["no_match" if c is None else ("same_label" if c == r["label"]
                                               else f"copy_{r['label']}_canonical_{c}")] += 1
    return dict(sorted(out.items()))


def class_dist(rows: list[dict]) -> dict[str, int]:
    c = Counter(r["label"] for r in rows)
    return {S.LABEL_NAMES[k]: c.get(k, 0) for k in S.LABEL_NAMES}


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def split_doc(name: str, rows: list[dict], meta: dict) -> dict:
    entries = [{
        "graph_id": r["graph_id"], "label": r["label"], "family_id": r["family_id"],
        "contract_stem": r["contract_stem"], "function_name": r["function_name"],
        "source_sha256": r["source_sha256"], "content_sha256": r["content_sha256"],
    } for r in sorted(rows, key=lambda r: r["graph_id"])]
    distinct: dict[int, set] = defaultdict(set)
    for r in rows:
        distinct[r["label"]].add(r["content_sha256"])
    return {"split": name, **meta, "num_graphs": len(entries),
            "class_distribution": class_dist(rows),
            "distinct_contents": len({r["content_sha256"] for r in rows}),
            "distinct_contents_by_class": {S.LABEL_NAMES[c]: len(distinct[c]) for c in S.LABEL_NAMES},
            "manifest_sha256": S.manifest_hash(entries), "entries": entries}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(S.SLITHER_MANIFEST))
    ap.add_argument("--out", default="data/splits/fgat_v1")
    ap.add_argument("--split-seed", type=int, default=20261023)
    ap.add_argument("--candidates", type=int, default=20000)
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--clone-jaccard", type=float, default=S.CLONE_JACCARD)
    ap.add_argument("--root-min-per-class", type=int, default=10)
    args = ap.parse_args()

    out = ROOT / args.out
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)

    with open(args.manifest) as f:
        manifest = json.load(f)
    manifest_sha = S.file_sha256(Path(args.manifest))
    print(f"manifest {args.manifest}: {len(manifest)} entries")

    records, inv_meta = build_inventory(manifest)
    excluded: list[dict] = []
    usable = []
    # A stem whose parsed file is not the file it names is a copy of the stem
    # that does name that file (verified by function names and graph hashes in
    # copy_check below); the copy is excluded and the correctly attributed
    # stem is kept.
    canonical_stem = {r["source_path"]: r["contract_stem"] for r in records
                      if r["source_path"] and r["source_path"] == r["nominal_source_path"]}
    stem_graphs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in records:
        stem_graphs[r["contract_stem"]].append((r["function_name"], r.get("content_sha256", "")))
    copy_check = Counter()
    for r in records:
        if "content_sha256" not in r or r["known_family"] is None or r["source_path"] is None \
                or r["function_in_source"] is False:
            excluded.append({"graph_id": r["graph_id"], "label": r["label"],
                             "split": None, "reason": "unresolved_mapping"})
        elif r["source_path"] != r["nominal_source_path"]:
            canon = canonical_stem.get(r["source_path"])
            same = canon is not None and sorted(stem_graphs[canon]) == sorted(stem_graphs[r["contract_stem"]])
            copy_check[(r["bug_category"], "identical_to_canonical" if same else "differs")] += 1
            excluded.append({"graph_id": r["graph_id"], "label": r["label"], "split": None,
                             "reason": "misattributed_parse_copy",
                             "copy_of": canon, "identical_to_canonical_stem": same})
        else:
            usable.append(r)
    inv_meta["copy_check"] = {f"{c}:{k}": v for (c, k), v in sorted(copy_check.items())}

    fam_map, fam_meta = build_families(usable, args.clone_jaccard)
    for r in records:
        r["family_id"] = fam_map.get(r["known_family"])

    # Exact duplicates and label conflicts (all usable graphs).
    by_content: dict[str, list[dict]] = defaultdict(list)
    by_wl: dict[str, list[dict]] = defaultdict(list)
    for r in usable:
        by_content[r["content_sha256"]].append(r)
        by_wl[r["wl_sha256"]].append(r)
    dup_groups = {h: g for h, g in by_content.items() if len(g) > 1}
    conflicts = {h: g for h, g in by_content.items() if len({r["label"] for r in g}) > 1}
    cross_family = {h: g for h, g in dup_groups.items() if len({r["family_id"] for r in g}) > 1}
    wl_extra = sum(1 for h, g in by_wl.items()
                   if len({r["content_sha256"] for r in g}) > 1)
    # Union-find over families joined by shared exact graphs (diagnostic).
    uf = S.UnionFind(sorted(set(fam_map.values())))
    for g in cross_family.values():
        fams = sorted({r["family_id"] for r in g})
        for f in fams[1:]:
            uf.union(fams[0], f)
    comp_sizes = sorted((sum(1 for r in usable if uf.find(r["family_id"]) == root)
                         for root in set(uf.find(f) for f in set(fam_map.values()))),
                        reverse=True)
    duplicate_report = {
        "usable_graphs": len(usable),
        "unique_contents": len(by_content),
        "duplicate_groups": len(dup_groups),
        "graphs_in_duplicate_groups": sum(len(g) for g in dup_groups.values()),
        "redundant_copies": sum(len(g) - 1 for g in dup_groups.values()),
        "cross_family_duplicate_groups": len(cross_family),
        "graphs_in_cross_family_groups": sum(len(g) for g in cross_family.values()),
        "label_conflict_groups": len(conflicts),
        "graphs_in_label_conflict_groups": sum(len(g) for g in conflicts.values()),
        "label_conflict_examples": [
            sorted({(r["function_name"], r["label"]) for r in g})[:6]
            for g in list(conflicts.values())[:10]
        ],
        "wl_groups_merging_distinct_contents": wl_extra,
        "family_components_joined_by_exact_duplicates": {
            "num_components": len(comp_sizes),
            "largest_component_graphs": comp_sizes[0] if comp_sizes else 0,
            "largest_component_fraction": round(comp_sizes[0] / len(usable), 4) if comp_sizes else 0,
            "sizes_top10": comp_sizes[:10],
        },
    }
    print(json.dumps({k: v for k, v in duplicate_report.items()
                      if k != "label_conflict_examples"}, indent=1))

    # Family-level split with the eval dedup policy inside the search cost.
    fam_counts: dict[str, Counter] = defaultdict(Counter)
    fam_rows: dict[str, list[dict]] = defaultdict(list)
    for r in usable:
        fam_counts[r["family_id"]][r["label"]] += 1
        fam_rows[r["family_id"]].append(r)
    families = sorted(fam_counts)
    fam_index = {f: i for i, f in enumerate(families)}
    label_idx = {c: i for i, c in enumerate(S.LABEL_NAMES)}
    # Graphs whose exact content also occurs in another family, grouped by
    # (own family, label, other families) so the search cost is vectorised.
    fams_with: dict[str, set[int]] = defaultdict(set)
    for r in usable:
        fams_with[r["content_sha256"]].add(fam_index[r["family_id"]])
    patterns: Counter = Counter()
    for r in usable:
        own = fam_index[r["family_id"]]
        others = fams_with[r["content_sha256"]] - {own}
        if others:
            patterns[(own, label_idx[r["label"]], frozenset(others))] += 1
    pat = list(patterns.items())
    pat_f = np.array([p[0][0] for p in pat], dtype=np.int64)
    pat_c = np.array([p[0][1] for p in pat], dtype=np.int64)
    pat_n = np.array([p[1] for p in pat], dtype=np.float64)
    pat_m = np.zeros((len(pat), len(families)), dtype=bool)
    for k, p in enumerate(pat):
        pat_m[k, list(p[0][2])] = True

    def eval_exclusion(assign: dict[str, str]) -> np.ndarray:
        a = np.array([S.SPLITS.index(assign[f]) for f in families])
        s = a[pat_f]
        in_train = (pat_m & (a == 0)).any(axis=1)
        in_train_or_val = (pat_m & (a <= 1)).any(axis=1)
        rm = ((s == 1) & in_train) | ((s == 2) & in_train_or_val)
        removed = np.zeros((3, len(S.LABEL_NAMES)))
        np.add.at(removed, (s[rm], pat_c[rm]), pat_n[rm])
        return removed

    targets = {"train": args.train, "val": args.val, "test": 1 - args.train - args.val}
    assign, search_meta = S.search_group_split(
        families, fam_counts, targets, args.split_seed, args.candidates, eval_exclusion)

    split_rows: dict[str, list[dict]] = {s: [] for s in S.SPLITS}
    seen = {"train": set(), "val": set()}
    for s in S.SPLITS:
        for f in families:
            if assign[f] != s:
                continue
            for r in fam_rows[f]:
                if s == "val" and r["content_sha256"] in seen["train"]:
                    excluded.append({"graph_id": r["graph_id"], "label": r["label"],
                                     "split": s, "reason": "exact_duplicate_of_train"})
                    continue
                if s == "test" and r["content_sha256"] in seen["train"]:
                    excluded.append({"graph_id": r["graph_id"], "label": r["label"],
                                     "split": s, "reason": "exact_duplicate_of_train"})
                    continue
                if s == "test" and r["content_sha256"] in seen["val"]:
                    excluded.append({"graph_id": r["graph_id"], "label": r["label"],
                                     "split": s, "reason": "exact_duplicate_of_val"})
                    continue
                split_rows[s].append(r)
        if s in seen:
            seen[s] = {r["content_sha256"] for r in split_rows[s]}

    # FLTrust root pool: whole train families, excluded from client training.
    train_fams = sorted({r["family_id"] for r in split_rows["train"]})
    train_count = Counter(r["family_id"] for r in split_rows["train"])
    root_fams: list[str] = []
    root_note = "infeasible"
    for f in sorted(train_fams, key=lambda f: (train_count[f], f)):
        fc = Counter(r["label"] for r in split_rows["train"] if r["family_id"] == f)
        if all(fc.get(c, 0) >= args.root_min_per_class for c in S.LABEL_NAMES):
            root_fams = [f]
            root_note = (f"smallest single train family with >= {args.root_min_per_class} "
                         "graphs of every class")
            break
    root_rows = [r for r in split_rows["train"] if r["family_id"] in root_fams]
    client_rows = [r for r in split_rows["train"] if r["family_id"] not in root_fams]
    root_hashes = {r["content_sha256"] for r in root_rows}
    client_hashes = {r["content_sha256"] for r in client_rows}

    # Overlap checks on the final manifests.
    def ids(rows):
        return {r["graph_id"] for r in rows}

    def fams(rows):
        return {r["family_id"] for r in rows}

    def srcs(rows):
        return {r["source_sha256"] for r in rows}

    def conts(rows):
        return {r["content_sha256"] for r in rows}

    def known(rows):
        return {r["known_family"] for r in rows}

    tr, va, te = split_rows["train"], split_rows["val"], split_rows["test"]
    overlap = {}
    for a, b, ra, rb in (("train", "val", tr, va), ("train", "test", tr, te),
                         ("val", "test", va, te), ("root", "client_train", root_rows, client_rows)):
        overlap[f"{a}|{b}"] = {
            "graph_ids": len(ids(ra) & ids(rb)),
            "families": len(fams(ra) & fams(rb)),
            "known_families": len(known(ra) & known(rb)),
            "source_files_sha256": len(srcs(ra) & srcs(rb)),
            "exact_graph_contents": len(conts(ra) & conts(rb)),
            "wl_hashes": len({r["wl_sha256"] for r in ra} & {r["wl_sha256"] for r in rb}),
        }

    meta = {"split_seed": args.split_seed, "source_manifest": rel(Path(args.manifest)),
            "source_manifest_sha256": manifest_sha}
    docs = {s: split_doc(s, split_rows[s], meta) for s in S.SPLITS}
    docs["fltrust_root"] = split_doc("fltrust_root", root_rows, meta)
    docs["client_train"] = split_doc("client_train", client_rows, meta)

    report = {
        "generated_by": "scripts/build_split_manifests.py",
        "git_head": git_head(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "args": vars(args),
        "source_manifest_sha256": manifest_sha,
        "inventory": {
            "graphs": len(records),
            "usable": len(usable),
            "unresolved": {k: len(v) for k, v in inv_meta["unresolved"].items()},
            "function_in_source": dict(Counter(str(r["function_in_source"]) for r in records)),
            "misattributed_copies": inv_meta["copy_check"],
            "misattributed_copy_label_vs_canonical": copy_label_agreement(records),
            "tensor_keys": inv_meta["tensor_keys"],
            "datasets": dict(Counter(r["dataset"] for r in records)),
            "stored_y_differs_from_manifest_label": sum(
                1 for r in usable if r.get("stored_y") is not None and r["stored_y"] != r["label"]),
            "class_distribution_all": class_dist(usable),
        },
        "families": {k: v for k, v in fam_meta.items()
                     if k not in ("known_to_family", "solidifi_variant_check")},
        "duplicates": duplicate_report,
        "split_search": {**search_meta, "targets": targets, "candidates": args.candidates},
        "family_assignment": {s: sorted(f for f in families if assign[f] == s) for s in S.SPLITS},
        "splits": {s: {"graphs": d["num_graphs"],
                       "families": len({e["family_id"] for e in d["entries"]}),
                       "class_distribution": d["class_distribution"],
                       "distinct_contents_by_class": d["distinct_contents_by_class"],
                       "manifest_sha256": d["manifest_sha256"]}
                   for s, d in docs.items()},
        "exclusions": dict(Counter(f'{x["split"]}:{x["reason"]}' for x in excluded)),
        "exclusions_by_class": {
            key: class_dist([x for x in excluded if f'{x["split"]}:{x["reason"]}' == key])
            for key in sorted({f'{x["split"]}:{x["reason"]}' for x in excluded})
        },
        "overlap_checks": overlap,
        "fltrust_root": {
            "families": root_fams, "rule": root_note,
            "graphs": len(root_rows), "class_distribution": class_dist(root_rows),
            "exact_contents_shared_with_client_train": len(root_hashes & client_hashes),
            "distinct_contents_by_class": docs["fltrust_root"]["distinct_contents_by_class"],
            "class_distribution_excluding_contents_in_client_train": class_dist(
                [r for r in root_rows if r["content_sha256"] not in client_hashes]),
        },
    }

    def dump(name, obj, indent=1):
        with open(out / name, "w") as f:
            json.dump(obj, f, indent=indent)

    dump("graph_inventory.json", {"source_manifest_sha256": manifest_sha, "records": records},
         indent=None)
    dump("families.json", {**fam_meta,
                           "members": {f: sorted({r["contract_stem"] for r in fam_rows[f]})
                                       for f in families}})
    for s, d in docs.items():
        dump(f"{s}.json", d)
    dump("exclusions.json", excluded, indent=None)
    dump("split_report.json", report)
    print(json.dumps({k: report[k] for k in ("splits", "exclusions", "overlap_checks", "fltrust_root")},
                     indent=1))


if __name__ == "__main__":
    main()
