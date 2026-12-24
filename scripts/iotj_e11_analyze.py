"""E11 analysis (PROTOCOL_E11.md outcomes P1-P5). Written after the hash; read-only on run outputs.

P1  validator verdicts and finalization per stage (ledger outcomes/verdicts).
P2  attribution: every ledger update hash recomputed from the stored artifact + metadata
    (hash_update_commitment, the validators' own check); post hoc forensics: L2 norm of each
    client's update relative to the installed state it started from, rank of client_00.
P3  Multi-Krum selection: rounds in which client_00 got weight 0, honest exclusions.
P4  pooled-CV metrics (n=962) with paired cluster-bootstrap differences.
P5  wall time per run (batch_log.jsonl).
Output: iotj_experiments/results/e11/analysis.json
"""
from __future__ import annotations
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from src.hashing import hash_update_commitment  # noqa: E402
import iotj_stats as S  # noqa: E402

RULES, ATKS = ["fedavg", "krum"], ["none", "sign_flip", "noise", "label_flip"]
RUNS = ROOT / "iotj_experiments/runs/e11"
PRED = ROOT / "iotj_experiments/results/predictions/e11"
MAL = "client_00"


def name(k, r, a):
    return f"iotj_e11_f{k}_{r}_{a}"


def run_checks(rd: Path):
    L = json.loads((rd / "results/chain_ledger.json").read_text())
    comp = json.loads((rd / "results/run_completion.json").read_text())
    vby = defaultdict(list)
    for v in L["verdicts"]:
        vby[v["round"]].append(v["verdict"])
    stages = []
    for o in L["outcomes"]:
        stages.append({"round": o["round"], "finalized": o["finalized"], "ok": o["num_ok"],
                       "reject": o["num_reject"], "verdicts": vby[o["round"]]})
    upd = {(u["round"], u["client_id"]): u["update_hash"] for u in L["updates"]}
    adir = rd / "results/artifacts"
    hash_ok, norms = 0, {}
    for (r, c), h in sorted(upd.items()):
        st = torch.load(adir / f"round{r:03d}_{c}.pt", map_location="cpu", weights_only=True)
        meta = json.loads((adir / f"round{r:03d}_{c}_meta.json").read_text())
        hash_ok += hash_update_commitment(st, None, meta) == h
        base = torch.load(rd / f"results/stage_states/stage_{r - 1:02d}_installed_state.pt",
                          map_location="cpu", weights_only=True)
        norms[(r, c)] = float(torch.sqrt(sum(((st[k].double() - base[k].double()) ** 2).sum()
                                             for k in st if st[k].is_floating_point())))
    rounds = sorted({r for r, _ in upd})
    ranks, ratio = [], []
    for r in rounds:
        cs = sorted({c for rr, c in upd if rr == r})
        order = sorted(cs, key=lambda c: -norms[(r, c)])
        ranks.append(order.index(MAL) + 1)
        others = [norms[(r, c)] for c in cs if c != MAL]
        ratio.append(norms[(r, MAL)] / float(np.median(others)))
    gl = sorted(L["globals"], key=lambda g: g["round"])
    weights = [{c: float(w) for c, w in g["weights"].items()} for g in gl]
    bound = all(g["client_update_hashes"].get(c) == upd[(g["round"], c)] for g in gl
                for c in g["client_update_hashes"])
    return {"status": comp["status"], "stages_completed": comp["stages_completed"],
            "stages": stages, "rules": sorted({g["aggregation_rule"] for g in gl}),
            "updates": len(upd), "update_hash_recomputed_ok": hash_ok,
            "globals_bind_update_hashes": bound,
            "mal_norm_rank": ranks, "mal_norm_over_median_other": [round(x, 3) for x in ratio],
            "weights": weights}


def main() -> int:
    per_run, missing = {}, []
    for k in range(5):
        for r in RULES:
            for a in ATKS:
                rd = RUNS / name(k, r, a)
                if not (rd / "results/run_completion.json").exists():
                    missing.append(name(k, r, a)); continue
                per_run[name(k, r, a)] = run_checks(rd)
    out = {"missing_runs": missing, "per_run": per_run}

    # P1
    p1 = {}
    for r in RULES:
        for a in ATKS:
            st = [s for k in range(5) if name(k, r, a) in per_run for s in per_run[name(k, r, a)]["stages"]]
            p1[f"{r}_{a}"] = {"stages": len(st), "finalized": sum(s["finalized"] for s in st),
                             "all_4_ok": sum(s["ok"] == 4 for s in st), "any_reject": sum(s["reject"] > 0 for s in st)}
    out["P1"] = p1

    # P2
    p2 = {}
    for r in RULES:
        for a in ATKS:
            rs = [per_run[name(k, r, a)] for k in range(5) if name(k, r, a) in per_run]
            rk = [x for q in rs for x in q["mal_norm_rank"]]
            rt = [x for q in rs for x in q["mal_norm_over_median_other"]]
            p2[f"{r}_{a}"] = {"updates": sum(q["updates"] for q in rs),
                             "update_hash_recomputed_ok": sum(q["update_hash_recomputed_ok"] for q in rs),
                             "globals_bind_update_hashes": all(q["globals_bind_update_hashes"] for q in rs),
                             "rounds": len(rk), "client00_largest_norm": sum(x == 1 for x in rk),
                             "client00_rank_hist": dict(sorted(Counter(rk).items())),
                             "norm_ratio_median": float(np.median(rt)) if rt else None,
                             "norm_ratio_min": min(rt) if rt else None, "norm_ratio_max": max(rt) if rt else None}
    out["P2"] = p2

    # P3
    p3 = {}
    for a in ATKS:
        ws = [w for k in range(5) if name(k, "krum", a) in per_run for w in per_run[name(k, "krum", a)]["weights"]]
        excl = Counter(c for w in ws for c, v in w.items() if v == 0.0)
        p3[a] = {"rounds": len(ws), "client00_excluded": excl.get(MAL, 0),
                 "exclusions_by_client": dict(sorted(excl.items())),
                 "selected_per_round": sorted(Counter(sum(v > 0 for v in w.values()) for w in ws).items())}
    out["P3"] = p3

    # P4
    items = S.cv_items()
    ids = sorted(items)
    y = np.array([items[f][0] for f in ids])
    boot = S.Boot(ids, items, 2000)
    preds, p4 = {}, {"n": len(ids), "systems": {}, "diffs": []}
    for r in RULES:
        for a in ATKS:
            sysn = f"{r}_{a}"
            pooled = {}
            for k in range(5):
                fp = PRED / f"{name(k, r, a)}__test.jsonl"
                if fp.exists():
                    pooled.update(S.read_preds(str(fp)))
            if set(pooled) != set(ids):
                p4["systems"][sysn] = {"incomplete": len(pooled)}; continue
            P = np.array([pooled[f] for f in ids])
            preds[sysn] = P
            m = S.point_metrics(y, P)
            bm = boot.metrics(P[None])
            p4["systems"][sysn] = {**{x: m[x] for x in S.METRICS if x in m},
                                   "boot95": {x: S.ci(bm[x]) for x in S.METRICS},
                                   "per_class": m["per_class"], "counts": m["counts"]}

    def diff(a, b):
        if a not in preds or b not in preds:
            return None
        ba, bb = boot.metrics(preds[a][None]), boot.metrics(preds[b][None])
        res = {}
        for x in S.METRICS:
            c = S.ci(ba[x] - bb[x])
            res[x] = {"point": p4["systems"][a][x] - p4["systems"][b][x], "boot95": c,
                      "resolved": bool(c is not None and (c[0] > 0 or c[1] < 0))}
        return {"a": a, "b": b, "metrics": res}
    for r in RULES:
        for a in ATKS[1:]:
            p4["diffs"].append(diff(f"{r}_{a}", f"{r}_none"))
    for a in ATKS:
        p4["diffs"].append(diff(f"krum_{a}", f"fedavg_{a}"))
    out["P4"] = p4

    # P5
    bl = ROOT / "iotj_experiments/logs/e11/batch_log.jsonl"
    secs = defaultdict(list)
    if bl.exists():
        for line in bl.read_text().splitlines():
            d = json.loads(line)
            if "sec" in d and "config" in d:
                stem = Path(d["config"]).stem
                secs[stem].append(d["sec"])                    # per arm (rule_attack)
                secs["rule:" + stem.split("_", 1)[0]].append(d["sec"])  # per rule
    out["P5"] = {r: {"runs": len(v), "median_sec": float(np.median(v)), "max_sec": max(v)} for r, v in secs.items()}

    import os
    dest = Path(os.environ.get("E11_ANALYSIS_OUT", ROOT / "iotj_experiments/results/e11/analysis.json"))  # override for test runs
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("missing_runs", "P1", "P3", "P5")}, indent=1))
    print(json.dumps(out["P2"], indent=1))
    for sname, s in p4["systems"].items():
        print(sname, {x: (round(s[x], 3) if isinstance(s.get(x), float) else s.get(x)) for x in ("macro_f1", "clean_fpr", "vuln_recall_binary")})
    for d in p4["diffs"]:
        if d:
            print(d["a"], "-", d["b"], "macroF1", round(d["metrics"]["macro_f1"]["point"], 3),
                  [round(v, 3) for v in d["metrics"]["macro_f1"]["boot95"]], d["metrics"]["macro_f1"]["resolved"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
