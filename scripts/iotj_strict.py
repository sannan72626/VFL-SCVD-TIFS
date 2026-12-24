"""PROTOCOL.md section 2 sensitivity analysis: test positives whose source family is also
held out in their fold (strictly family-disjoint from training; 12 functions pooled).

For every CV-scope system, reports exact (per-class) and binary (any vulnerable class)
recall on this subset, per seed and seed-averaged. Reads prediction files only.
Writes iotj_experiments/results/stats/strict_disjoint.json.
"""
from __future__ import annotations

import glob
import json
import os
import re
import statistics
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, "iotj_experiments/results/predictions")
FAM_FOLD = json.load(open(os.path.join(ROOT, "iotj_experiments/splits/cv5_summary.json")))["family_fold"]
FN_FOLD = {e["function_id"]: k for k in range(5)
           for e in json.load(open(os.path.join(ROOT, f"iotj_experiments/splits/cv5_fold{k}/test.json")))["entries"]}


def rows(path):
    with open(path) as f:
        return [r for r in map(json.loads, f) if "_meta" not in r]


def system_files():
    out = defaultdict(lambda: defaultdict(list))          # system -> seed -> files
    for f in glob.glob(os.path.join(PRED, "cv/*__test.jsonl")):
        m = re.match(r"iotj_cv_f(\d)_s(\d+)_(.+)__test\.jsonl", os.path.basename(f))
        out[f"E1:{m[3]}"][m[2]].append(f)
    for f in glob.glob(os.path.join(PRED, "central/*__test.jsonl")):
        m = re.match(r"(\w+)_f(\d)_s(\d+)__test\.jsonl", os.path.basename(f))
        out[f"E3:{m[1]}"][m[3]].append(f)
    for view in ("anon", "raw"):
        for f in glob.glob(os.path.join(PRED, f"codebert_{view}/*__test.jsonl")):
            m = re.search(r"_f(\d)_s(\d+)__test\.jsonl", f)
            out[f"C1:codebert_{view}"][m[2]].append(f)
    for f in glob.glob(os.path.join(PRED, "llm/*.jsonl")):
        out[f"C2:{os.path.basename(f)[:-6]}"]["0"].append(f)
    return out


def main():
    res, subset_ids = {}, None
    for name, seeds in sorted(system_files().items()):
        per_seed = {}
        for seed, files in sorted(seeds.items()):
            rs = [r for f in files for r in rows(f)]
            strict = [r for r in rs if r["label"] > 0 and FAM_FOLD[r["family_id"]] == FN_FOLD[r["function_id"]]]
            ids = sorted(r["function_id"] for r in strict)
            subset_ids = subset_ids or ids
            assert ids == subset_ids, (name, seed, "strict subset differs")
            per_seed[seed] = {"n": len(strict),
                              "exact": sum(r["pred"] == r["label"] for r in strict),
                              "binary": sum(r["pred"] > 0 for r in strict)}
        n = next(iter(per_seed.values()))["n"]
        res[name] = {"n": n, "seeds": len(per_seed), "per_seed": per_seed,
                     "exact_recall_mean": statistics.fmean(v["exact"] / n for v in per_seed.values()),
                     "binary_recall_mean": statistics.fmean(v["binary"] / n for v in per_seed.values())}
    out = os.path.join(ROOT, "iotj_experiments/results/stats/strict_disjoint.json")
    with open(out, "w") as f:
        json.dump({"subset_function_ids": subset_ids, "systems": res}, f, indent=1)
    for k, v in res.items():
        print(f"{k:28s} n={v['n']} seeds={v['seeds']} exact={v['exact_recall_mean']:.3f} "
              f"binary={v['binary_recall_mean']:.3f}")


if __name__ == "__main__":
    main()
