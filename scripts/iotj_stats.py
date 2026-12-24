"""Metrics and statistics for the IoT-J experiments (iotj_experiments/PROTOCOL.md section 4).

Per seed: predictions pooled over the 5 CV folds (or taken on one split), then
  per-class recall and precision with 95% Wilson intervals, macro-F1 over 4 classes,
  balanced accuracy, clean FPR (clean -> any vulnerable class), binary vulnerable
  recall (vulnerable -> any vulnerable class).
Across seeds: mean, SD and all per-seed values.
Uncertainty: cluster bootstrap (2,000 resamples, stratified by class; clusters are
evidence units for positives and families for negatives; percentile intervals) on
seed-averaged metrics; paired differences use the same resample for both systems.

Cluster ids come from the split manifests (test.json / val.json). fltrust_root is
never opened. Usage: iotj_stats.py [--resamples 2000] [--out iotj_experiments/results/stats]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, "iotj_experiments/results/predictions")
K = 4
CLASSES = ["clean", "reentrancy", "arithmetic", "timestamp"]
BOOT_SEED = 20261208
METRICS = ["macro_f1", "balanced_acc", "clean_fpr", "vuln_recall_binary",
           "recall_reentrancy", "recall_arithmetic", "recall_timestamp",
           "precision_reentrancy", "precision_arithmetic", "precision_timestamp"]


# ------------------------------------------------------------------ io
def manifest_entries(path):
    assert not path.endswith("fltrust_root.json")
    with open(path) as f:
        return json.load(f)["entries"]


def cv_items():
    """function_id -> (label, cluster) over the pooled CV test functions."""
    items = {}
    for k in range(5):
        for e in manifest_entries(os.path.join(ROOT, f"iotj_experiments/splits/cv5_fold{k}/test.json")):
            assert e["function_id"] not in items
            items[e["function_id"]] = (e["label"], cluster_of(e))
    return items


def frozen_items(split):
    return {e["function_id"]: (e["label"], cluster_of(e)) for e in
            manifest_entries(os.path.join(ROOT, f"data/splits/fgat_v3/{split}.json"))}


def cluster_of(e):
    return f"unit:{e['unit']}" if e["label"] != 0 else f"fam:{e['family_id']}"


def read_preds(path):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "_meta" in r:
                continue
            out[r["function_id"]] = int(r["pred"])
    return out


# ------------------------------------------------------------------ metrics
def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def from_confusion(cm):
    """cm[..., true, pred] (weighted counts) -> dict of metric arrays."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support = cm.sum(-1)
    predicted = cm.sum(-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = np.where(support > 0, tp / support, np.nan)
        prec = np.where(predicted > 0, tp / predicted, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    f1 = np.where(support > 0, f1, np.nan)
    out = {"macro_f1": np.nanmean(f1, -1), "balanced_acc": np.nanmean(rec, -1)}
    clean_n = cm[..., 0, :].sum(-1)
    vuln_n = cm[..., 1:, :].sum((-1, -2))
    with np.errstate(invalid="ignore", divide="ignore"):
        out["clean_fpr"] = cm[..., 0, 1:].sum(-1) / clean_n
        out["vuln_recall_binary"] = cm[..., 1:, 1:].sum((-1, -2)) / vuln_n
    for c in range(1, K):
        out[f"recall_{CLASSES[c]}"] = rec[..., c]
        out[f"precision_{CLASSES[c]}"] = prec[..., c]
    return out


def point_metrics(y, p):
    cm = np.zeros((K, K))
    np.add.at(cm, (y, p), 1)
    m = {k: float(v) for k, v in from_confusion(cm).items()}
    per_class = {}
    for c in range(K):
        n_true, n_pred, tp = int((y == c).sum()), int((p == c).sum()), int(((y == c) & (p == c)).sum())
        per_class[CLASSES[c]] = {"tp": tp, "support": n_true, "predicted": n_pred,
                                 "recall": tp / n_true if n_true else None,
                                 "recall_wilson95": wilson(tp, n_true),
                                 "precision": tp / n_pred if n_pred else None,
                                 "precision_wilson95": wilson(tp, n_pred)}
    fp_clean = int(((y == 0) & (p != 0)).sum())
    vul_hit = int(((y != 0) & (p != 0)).sum())
    m["clean_fpr_wilson95"] = wilson(fp_clean, int((y == 0).sum()))
    m["vuln_recall_binary_wilson95"] = wilson(vul_hit, int((y != 0).sum()))
    m["counts"] = {"clean_fp": fp_clean, "vuln_detected_any": vul_hit, "n": int(len(y)),
                   "confusion": cm.astype(int).tolist()}
    m["per_class"] = per_class
    return m


class Boot:
    """Stratified cluster bootstrap weights over a fixed item order."""

    def __init__(self, ids, items, B, seed=BOOT_SEED):
        rng = np.random.default_rng(seed)
        self.ids = ids
        idx = {f: i for i, f in enumerate(ids)}
        strata = defaultdict(lambda: defaultdict(list))
        for f in ids:
            lab, cl = items[f]
            strata[lab][cl].append(idx[f])
        W = np.zeros((B, len(ids)))
        for lab, clusters in strata.items():
            keys = sorted(clusters)
            draws = rng.integers(0, len(keys), size=(B, len(keys)))
            for b in range(B):
                for j in draws[b]:
                    W[b, clusters[keys[j]]] += 1
        self.W = W
        self.y = np.array([items[f][0] for f in ids])

    def metrics(self, P):
        """P: [S, N] predictions for S seeds -> dict metric -> [B] seed-averaged."""
        B, N = self.W.shape
        acc = defaultdict(lambda: np.zeros(B))
        for p in P:
            code = self.y * K + p
            cm = np.zeros((B, K * K))
            for c in range(K * K):
                mask = code == c
                if mask.any():
                    cm[:, c] = self.W[:, mask].sum(1)
            for k, v in from_confusion(cm.reshape(B, K, K)).items():
                acc[k] += v
        return {k: v / len(P) for k, v in acc.items()}


def ci(a):
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return None
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


# ------------------------------------------------------------------ systems
def collect():
    """system name -> {"scope": cv|frozen_test|frozen_val, "seeds": {seed: {fid: pred}}}."""
    sys_ = defaultdict(lambda: {"seeds": defaultdict(dict)})

    def add(name, scope, seed, preds):
        s = sys_[name]
        s["scope"] = scope
        s["seeds"][seed].update(preds)

    for f in glob.glob(os.path.join(PRED, "cv/iotj_cv_f*_s*_*__test.jsonl")):
        m = re.search(r"iotj_cv_f(\d)_s(\d+)_(.+)__test\.jsonl$", f)
        add(f"E1:{m.group(3)}", "cv", int(m.group(2)), read_preds(f))
    for f in glob.glob(os.path.join(PRED, "central/*_f*_s*__test.jsonl")):
        m = re.search(r"/([AB]\d)_f(\d)_s(\d+)__test\.jsonl$", f)
        add(f"E3:{m.group(1)}", "cv", int(m.group(3)), read_preds(f))
    for view in ("anon", "raw"):
        for f in glob.glob(os.path.join(PRED, f"codebert_{view}/codebert_{view}_f*_s*__test.jsonl")):
            m = re.search(r"_f(\d)_s(\d+)__test\.jsonl$", f)
            add(f"C1:codebert_{view}", "cv", int(m.group(2)), read_preds(f))
    for f in glob.glob(os.path.join(PRED, "llm/*.jsonl")):
        add(f"C2:{os.path.basename(f)[:-6]}", "cv", 0, read_preds(f))
    for f in glob.glob(os.path.join(PRED, "seeds/*.jsonl")):
        m = re.search(r"/(.+)__(test|val)\.jsonl$", f)
        meta = json.loads(open(f).readline())["_meta"]
        cond = re.sub(r"^.*?_(centralized|fedavg|local_client_\d\d)$", r"\1", meta["experiment_name"])
        add(f"E2:{cond}:{m.group(2)}", f"frozen_{m.group(2)}", int(meta["seed"]), read_preds(f))
    return sys_


def complete(system, items):
    """Seeds whose predictions cover every item exactly."""
    return {s: p for s, p in system["seeds"].items() if set(p) == set(items)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(ROOT, "iotj_experiments/results/stats"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    scopes = {"cv": cv_items(), "frozen_test": frozen_items("test"), "frozen_val": frozen_items("val")}
    boots = {}
    systems = collect()
    results, incomplete = {}, {}
    seed_preds = {}
    for name in sorted(systems):
        s = systems[name]
        items = scopes[s["scope"]]
        ok = complete(s, items)
        partial = sorted(set(s["seeds"]) - set(ok))
        if partial:
            incomplete[name] = {str(k): len(s["seeds"][k]) for k in partial}
        if not ok:
            continue
        ids = sorted(items)
        if s["scope"] not in boots:
            boots[s["scope"]] = Boot(ids, items, a.resamples)
        y = boots[s["scope"]].y
        P = np.array([[ok[seed][f] for f in ids] for seed in sorted(ok)])
        seed_preds[name] = P
        per_seed = {str(seed): point_metrics(y, P[i]) for i, seed in enumerate(sorted(ok))}
        agg = {}
        for m in METRICS:
            vals = [per_seed[str(sd)][m] for sd in sorted(ok)]
            agg[m] = {"mean": float(np.nanmean(vals)),
                      "sd": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else None,
                      "per_seed": vals}
        bm = boots[s["scope"]].metrics(P)
        for m in METRICS:
            agg[m]["boot95"] = ci(bm[m])
        results[name] = {"scope": s["scope"], "n_items": len(ids), "seeds": sorted(ok),
                         "metrics": agg, "per_seed": per_seed}

    # ---- paired differences ------------------------------------------------
    def diff(a_name, b_name):
        if a_name not in seed_preds or b_name not in seed_preds:
            return None
        sc = results[a_name]["scope"]
        assert sc == results[b_name]["scope"]
        ba, bb = boots[sc].metrics(seed_preds[a_name]), boots[sc].metrics(seed_preds[b_name])
        out = {}
        for m in METRICS:
            d = ba[m] - bb[m]
            pt = results[a_name]["metrics"][m]["mean"] - results[b_name]["metrics"][m]["mean"]
            c = ci(d)
            out[m] = {"point": pt, "boot95": c,
                      "resolved": bool(c is not None and (c[0] > 0 or c[1] < 0))}
        return {"a": a_name, "b": b_name, "metrics": out}

    diffs = []
    for prefix, scope_suffix in (("E1", ""), ("E2", ":test"), ("E2", ":val")):
        fed, cen = f"{prefix}:fedavg{scope_suffix}", f"{prefix}:centralized{scope_suffix}"
        locs = [f"{prefix}:local_client_0{i}{scope_suffix}" for i in range(3)]
        locs = [x for x in locs if x in results]
        if fed in results and cen in results:
            diffs.append(diff(fed, cen))
        if fed in results and locs:
            best = max(locs, key=lambda x: results[x]["metrics"]["macro_f1"]["mean"])
            d = diff(fed, best)
            d["note"] = "best local client chosen by test macro-F1 point estimate (favours the local baseline)"
            diffs.append(d)
    ref = "E3:A0"
    for name in results:
        if name != ref and results[name]["scope"] == "cv" and name.split(":")[0] in ("E3", "C1", "C2"):
            diffs.append(diff(name, ref))
    if "E1:centralized" in results and ref in results:
        diffs.append(diff("E1:centralized", ref))
    diffs = [d for d in diffs if d]

    # ---- Slither (C3) ------------------------------------------------------
    slither = None
    sf = os.path.join(ROOT, "iotj_experiments/results/slither/function_flags.jsonl")
    if os.path.exists(sf):
        rows = [json.loads(x) for x in open(sf)]
        cvi = scopes["cv"]
        assert {r["function_id"] for r in rows} == set(cvi)
        slither = {"n_functions": len(rows), "not_analysed": sum(not r["analysed"] for r in rows)}
        for c, flag in ((1, "flag_reentrancy"), (3, "flag_timestamp")):
            pos = [r for r in rows if r["label"] == c]
            k = sum(r[flag] for r in pos)
            slither[f"recall_{CLASSES[c]}"] = {"k": k, "n": len(pos), "value": k / len(pos),
                                               "wilson95": wilson(k, len(pos)),
                                               "not_analysed": sum(not r["analysed"] for r in pos)}
        clean = [r for r in rows if r["label"] == 0]
        for flag in ("flag_reentrancy", "flag_timestamp"):
            k = sum(r[flag] for r in clean)
            slither[f"clean_{flag}_rate"] = {"k": k, "n": len(clean), "value": k / len(clean),
                                            "wilson95": wilson(k, len(clean))}
        k = sum(r["flag_reentrancy"] or r["flag_timestamp"] for r in clean)
        slither["clean_any_flag_rate"] = {"k": k, "n": len(clean), "value": k / len(clean),
                                         "wilson95": wilson(k, len(clean))}
        ar = [r for r in rows if r["label"] == 2]
        slither["arithmetic"] = f"no mapped detector ({len(ar)} positives not scored)"

    out = {"resamples": a.resamples, "bootstrap_seed": BOOT_SEED,
           "scopes": {k: {"n": len(v), "by_class": {CLASSES[c]: sum(1 for x in v.values() if x[0] == c)
                                                     for c in range(K)},
                          "clusters": len({x[1] for x in v.values()})} for k, v in scopes.items()},
           "systems": results, "differences": diffs, "slither": slither,
           "incomplete_systems": incomplete}
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(out, f, indent=1)

    # ---- markdown summary ----------------------------------------------------
    def fmt(m):
        if m["sd"] is None:
            return f"{m['mean']:.3f}"
        return f"{m['mean']:.3f}±{m['sd']:.3f}"

    def fci(c):
        return "–" if c is None else f"[{c[0]:.3f}, {c[1]:.3f}]"

    L = ["# IoT-J statistics (generated by scripts/iotj_stats.py)", "",
         f"Bootstrap: {a.resamples} stratified cluster resamples, seed {BOOT_SEED}.", ""]
    for sc in ("cv", "frozen_test", "frozen_val"):
        names = [n for n in results if results[n]["scope"] == sc]
        if not names:
            continue
        L += [f"## Scope {sc} (n={out['scopes'][sc]['n']}, {out['scopes'][sc]['by_class']})", "",
              "| System | seeds | macro-F1 | 95% CI | bal. acc | clean FPR | vuln recall (bin) | R re | R ar | R ts |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for n in names:
            mm = results[n]["metrics"]
            L.append(f"| {n} | {len(results[n]['seeds'])} | {fmt(mm['macro_f1'])} | {fci(mm['macro_f1']['boot95'])} | "
                     f"{fmt(mm['balanced_acc'])} | {fmt(mm['clean_fpr'])} | {fmt(mm['vuln_recall_binary'])} | "
                     f"{fmt(mm['recall_reentrancy'])} | {fmt(mm['recall_arithmetic'])} | {fmt(mm['recall_timestamp'])} |")
        L.append("")
    L += ["## Paired differences (a − b, seed-averaged; resolved = 95% CI excludes 0)", "",
          "| a | b | ΔmacroF1 | 95% CI | Δbal.acc | 95% CI | ΔcleanFPR | 95% CI |", "|---|---|---|---|---|---|---|---|"]
    for d in diffs:
        m = d["metrics"]
        L.append(f"| {d['a']} | {d['b']} | {m['macro_f1']['point']:+.3f}{'*' if m['macro_f1']['resolved'] else ''} | "
                 f"{fci(m['macro_f1']['boot95'])} | {m['balanced_acc']['point']:+.3f}{'*' if m['balanced_acc']['resolved'] else ''} | "
                 f"{fci(m['balanced_acc']['boot95'])} | {m['clean_fpr']['point']:+.3f}{'*' if m['clean_fpr']['resolved'] else ''} | "
                 f"{fci(m['clean_fpr']['boot95'])} |")
    if slither:
        L += ["", "## Slither (C3)", "", "```", json.dumps(slither, indent=1), "```"]
    if incomplete:
        L += ["", "## Incomplete systems (not scored)", "", "```", json.dumps(incomplete, indent=1), "```"]
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
