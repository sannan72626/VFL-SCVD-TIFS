"""Supplementary to PROTOCOL.md section 4 (see DEVIATIONS.md D1): paired differences of
FedAvg against *each* local-only client, not only the best one, for E1 (CV) and E2
(frozen test). Uses the same bootstrap item order and seed as iotj_stats.py, so the
resamples are identical to those behind results/stats/summary.md.
Writes iotj_experiments/results/stats/fedavg_vs_each_local.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iotj_stats as S  # noqa: E402

METRICS = ["macro_f1", "balanced_acc", "clean_fpr", "vuln_recall_binary"]


def main():
    scopes = {"cv": S.cv_items(), "frozen_test": S.frozen_items("test")}
    systems = S.collect()
    boots, preds, out = {}, {}, []
    for name, s in systems.items():
        if s["scope"] not in scopes:
            continue
        items = scopes[s["scope"]]
        ok = S.complete(s, items)
        ids = sorted(items)
        if s["scope"] not in boots:
            boots[s["scope"]] = S.Boot(ids, items, 2000)
        preds[name] = (s["scope"], np.array([[ok[sd][f] for f in ids] for sd in sorted(ok)]))
    for prefix, suf in (("E1", ""), ("E2", ":test")):
        fed = f"{prefix}:fedavg{suf}"
        sc, Pf = preds[fed]
        bf = boots[sc].metrics(Pf)
        for i in range(3):
            loc = f"{prefix}:local_client_0{i}{suf}"
            _, Pl = preds[loc]
            bl = boots[sc].metrics(Pl)
            row = {"a": fed, "b": loc, "metrics": {}}
            for m in METRICS:
                pa = np.mean([S.point_metrics(boots[sc].y, p)[m] for p in Pf])
                pb = np.mean([S.point_metrics(boots[sc].y, p)[m] for p in Pl])
                c = S.ci(bf[m] - bl[m])
                row["metrics"][m] = {"point": float(pa - pb), "boot95": c,
                                     "resolved": bool(c is not None and (c[0] > 0 or c[1] < 0))}
            out.append(row)
            mm = row["metrics"]["macro_f1"]
            print(f"{fed} - {loc}: dmF1 {mm['point']:+.3f} [{mm['boot95'][0]:+.3f}, {mm['boot95'][1]:+.3f}]"
                  f"{' *' if mm['resolved'] else ''}  dBA {row['metrics']['balanced_acc']['point']:+.3f}"
                  f" {row['metrics']['balanced_acc']['boot95']}")
    with open(os.path.join(S.ROOT, "iotj_experiments/results/stats/fedavg_vs_each_local.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
