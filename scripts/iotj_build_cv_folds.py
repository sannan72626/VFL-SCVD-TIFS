"""IoT-J revision E1: grouped 5-fold cross-validation manifests (iotj_experiments/PROTOCOL.md §2).

Population: the 12,454 supervised rows of data/function_graphs_v3 (label ledger), with
family_id from V2.build_families(.., 0.70) and evidence units from V2.build_units, exactly
as scripts/build_split_manifests_v3.py derives them.

Fold assignment (seed 20261208, deterministic):
  * positive evidence units, per class: sorted ids -> rng.permutation -> stable sort by
    descending distinct isomorphic inputs; each unit to the fold with the fewest distinct
    inputs of that class (ties: fewest positive inputs overall, lowest fold);
  * families (all 127): same ordering by descending distinct negative inputs; each to the
    fold with the fewest distinct negative inputs (ties: lowest fold).
Fold k:
  test  = negatives whose family is in k  +  positives whose unit is in k
  train = rows whose family is not in k, excluding positives whose unit is in k
  (positives with family in k but unit not in k are used nowhere in fold k).
Test is deduplicated against train (isomorphic_input, then function_text) and within
itself (one row per isomorphic input / function text), as in build_split_manifests_v3.

Writes iotj_experiments/splits/cv5_fold{k}/ {train,client_train,test,split_report}.json +
SHA256SUMS, in the fgat_v3 manifest format read by src/fgat_v3_federated.py.
No val or fltrust_root manifest is written.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import dataset_v3 as D  # noqa: E402
from src import graph_v3 as G  # noqa: E402

_spec = importlib.util.spec_from_file_location("v2", ROOT / "scripts/build_split_manifests_v2.py")
V2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V2)
_spec3 = importlib.util.spec_from_file_location("v3b", ROOT / "scripts/build_split_manifests_v3.py")
V3B = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(V3B)

FOLD_SEED = 20261208
K = 5
OUT = ROOT / "iotj_experiments" / "splits"
NAMES = {0: "no_known_bug", 1: "reentrancy", 2: "arithmetic", 3: "timestamp"}


def population() -> list[dict]:
    v3 = ROOT / "data/function_graphs_v3"
    functions = {f["function_id"]: f for f in json.loads((v3 / "functions.json").read_text())}
    ledger = json.loads((v3 / "label_ledger.json").read_text())
    rows = [{**functions[l["function_id"]], **l} for l in ledger]
    fam_map, _ = V2.build_families(rows, 0.70)
    pop = [dict(r, label=r["supervised_label"]) for r in rows if r["supervised_label"] is not None]
    for r in pop:
        r["status"] = "positive" if r["label"] > 0 else "negative"
        r["family_id"] = fam_map[r["family"]]
    units = V2.build_units(pop)
    for r in pop:
        r["unit"] = units.get(r["function_id"])
    return pop


def ordered(ids: list[str], size: dict[str, int], rng) -> list[str]:
    ids = sorted(ids)
    perm = [ids[int(j)] for j in rng.permutation(len(ids))]
    return [perm[j] for j in sorted(range(len(perm)), key=lambda j: (-size[perm[j]], j))]


def assign(pop: list[dict]):
    rng = np.random.default_rng(FOLD_SEED)
    unit_iso = defaultdict(set)
    unit_cls = {}
    fam_neg_iso = defaultdict(set)
    for r in pop:
        fam_neg_iso[r["family_id"]]  # every family
        if r["label"] > 0:
            unit_iso[r["unit"]].add(r["isomorphic_input"])
            unit_cls.setdefault(r["unit"], r["label"])
            assert unit_cls[r["unit"]] == r["label"]
        else:
            fam_neg_iso[r["family_id"]].add(r["isomorphic_input"])
    unit_fold, load_c, load_p = {}, np.zeros((4, K)), np.zeros(K)
    for c in (1, 2, 3):
        us = [u for u in unit_iso if unit_cls[u] == c]
        for u in ordered(us, {u: len(unit_iso[u]) for u in us}, rng):
            k = min(range(K), key=lambda f: (load_c[c, f], load_p[f], f))
            unit_fold[u] = k
            load_c[c, k] += len(unit_iso[u])
            load_p[k] += len(unit_iso[u])
    fam_fold, load_n = {}, np.zeros(K)
    fams = list(fam_neg_iso)
    for f in ordered(fams, {f: len(fam_neg_iso[f]) for f in fams}, rng):
        k = min(range(K), key=lambda j: (load_n[j], j))
        fam_fold[f] = k
        load_n[k] += len(fam_neg_iso[f])
    return unit_fold, fam_fold


def dedup_test(test: list[dict], train: list[dict]):
    tr_iso = {r["isomorphic_input"] for r in train}
    tr_txt = {r["function_text"] for r in train}
    keep, texts, excluded = {}, set(), []
    for r in sorted(test, key=lambda r: r["function_id"]):
        iso, txt = r["isomorphic_input"], r["function_text"]
        reason = None
        if iso in tr_iso:
            reason = "isomorphic_input_in_train"
        elif txt in tr_txt:
            reason = "function_text_in_train"
        elif iso in keep:
            keep[iso]["copies_in_split"] = keep[iso].get("copies_in_split", 1) + 1
            reason = "duplicate_isomorphic_input_within_test"
        elif txt in texts:
            reason = "duplicate_function_text_within_test"
        if reason:
            excluded.append({"function_id": r["function_id"], "label": r["label"], "reason": reason})
            continue
        keep[iso] = r
        texts.add(txt)
    return list(keep.values()), excluded


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    pop = population()
    assert len(pop) == 12454, len(pop)
    unit_fold, fam_fold = assign(pop)
    meta = {"split_seed": FOLD_SEED, "representation": G.REPRESENTATION_VERSION,
            "storage_format": D.STORAGE_FORMAT, "source": "data/function_graphs_v3",
            "confirmatory_eligible": False}
    summary = {"fold_seed": FOLD_SEED, "folds": []}
    OUT.mkdir(parents=True, exist_ok=True)
    for k in range(K):
        d = OUT / f"cv5_fold{k}"
        if d.exists():
            raise FileExistsError(d)
        train, test, unused = [], [], []
        for r in pop:
            r = dict(r)
            r.pop("copies_in_split", None)
            fin, uin = fam_fold[r["family_id"]] == k, (r["unit"] is not None and unit_fold[r["unit"]] == k)
            if r["label"] == 0:
                (test if fin else train).append(r)
            elif uin:
                test.append(r)
            elif not fin:
                train.append(r)
            else:
                unused.append(r)
        test_kept, excluded = dedup_test(test, train)
        # sanity: disjointness
        tr_iso = {r["isomorphic_input"] for r in train}
        tr_txt = {r["function_text"] for r in train}
        assert not any(r["isomorphic_input"] in tr_iso or r["function_text"] in tr_txt for r in test_kept)
        assert not ({r["unit"] for r in train if r["unit"]} & {r["unit"] for r in test_kept if r["unit"]})
        assert not ({r["family_id"] for r in train} & {r["family_id"] for r in test_kept if r["label"] == 0})
        tm = dict(meta, split_dir_version=f"iotj_cv5_fold{k}")
        docs = {"train": V3B.split_doc("train", train, tm),
                "client_train": V3B.split_doc("client_train", train, tm),
                "test": V3B.split_doc("test", test_kept, tm)}
        strict = [r for r in test_kept if r["label"] > 0 and fam_fold[r["family_id"]] == k]
        rep = {
            "generated_by": "scripts/iotj_build_cv_folds.py", "fold": k, "num_folds": K,
            "fold_seed": FOLD_SEED, "protocol": "iotj_experiments/PROTOCOL.md",
            "readiness": {"confirmatory_eligible": False, "status": "exploratory_only",
                          "blockers": ["grouped CV fold of benchmark-derived labels; negatives are "
                                       "'no known bug', not verified secure"]},
            "test_families": sorted(f for f, j in fam_fold.items() if j == k),
            "test_units": sorted(u for u, j in unit_fold.items() if j == k),
            "rows": {"train": len(train), "test_before_dedup": len(test),
                     "test": len(test_kept), "unused_positive_family_in_fold": len(unused)},
            "class_distribution": {s: docs[s]["class_distribution"] for s in ("train", "test")},
            "test_exclusions": dict(Counter(e["reason"] for e in excluded)),
            "test_positive_strictly_family_disjoint": dict(Counter(NAMES[r["label"]] for r in strict)),
            "test_positive_units": {NAMES[c]: len({r["unit"] for r in test_kept if r["label"] == c})
                                    for c in (1, 2, 3)},
        }
        d.mkdir(parents=True)
        files = {}
        for name, doc in docs.items():
            raw = json.dumps(doc, indent=1).encode()
            (d / f"{name}.json").write_bytes(raw)
            files[f"{name}.json"] = sha(raw)
        raw = json.dumps(rep, indent=1).encode()
        (d / "split_report.json").write_bytes(raw)
        files["split_report.json"] = sha(raw)
        (d / "SHA256SUMS").write_text("".join(f"{v}  {n}\n" for n, v in sorted(files.items())))
        (d / "test_exclusions.json").write_text(json.dumps(excluded, indent=1))
        summary["folds"].append(rep)
        print(k, rep["rows"], rep["class_distribution"], rep["test_exclusions"],
              rep["test_positive_units"], "strict:", rep["test_positive_strictly_family_disjoint"])
    (OUT / "cv5_summary.json").write_text(json.dumps(
        {**summary, "unit_fold": dict(sorted(unit_fold.items())),
         "family_fold": dict(sorted(fam_fold.items()))}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
