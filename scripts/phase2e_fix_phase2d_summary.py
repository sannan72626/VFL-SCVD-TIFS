"""Versioned Phase 2D learnability summary without the consistency key collision (Phase 2E).

    env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B scripts/phase2e_fix_phase2d_summary.py

phase2d/learnability/summary.json was built (scripts/phase2d_learnability.py:349-353)
as {"consistency_fresh_weights": <raw>, "consistency_final": <raw>, ..., **judge(...)};
judge() returns pass/fail dicts under the same two keys, so the raw logit
differences were overwritten. This script reads the historical files without
changing them and writes phase2e/phase2d_learnability_summary_v2.json with
both, under distinct keys. No model is run.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SRC = {"summary": ROOT / "phase2d/learnability/summary.json",
       "runs": ROOT / "phase2d/learnability/runs.json",
       "config": ROOT / "phase2d/configs/learnability.yaml"}
OUT = ROOT / "phase2e/phase2d_learnability_summary_v2.json"
KEYS = ("consistency_fresh_weights", "consistency_final")


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    summary = json.loads(SRC["summary"].read_text())
    runs = json.loads(SRC["runs"].read_text())["results"]
    crit = yaml.safe_load(SRC["config"].read_text())["criteria"]

    variants = {}
    for name, v in summary["variants"].items():
        fixed = {k: x for k, x in v.items() if k not in KEYS}
        for k in KEYS:
            raw = runs[name][k]
            fixed[f"{k}_raw"] = {x: y for x, y in raw.items() if x != "pairs"}
            fixed[f"{k}_judgement"] = v[k]
        fixed["pairs_fresh_weights"] = runs[name]["consistency_fresh_weights"]["pairs"]
        if fixed["pairs_final"] != runs[name]["consistency_final"]["pairs"]:
            sys.exit(f"{name}: pairs_final differs between summary and runs")
        variants[name] = fixed

    doc = {**{k: x for k, x in summary.items() if k != "variants"},
           "variants": variants,
           "summary_version": "2",
           "supersedes": {"path": "phase2d/learnability/summary.json",
                          "defect": "judge() pass/fail dicts overwrote the raw consistency_* "
                                    "values (scripts/phase2d_learnability.py:349-353)",
                          "historical_file_modified": False},
           "criteria": crit,
           "rebuilt_from_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in SRC.values()},
           "generated_by": "scripts/phase2e_fix_phase2d_summary.py"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "x") as f:
        json.dump(doc, f, indent=1)
    for name, v in variants.items():
        print(name, {k: {"batch": v[f"{k}_raw"]["batch_independence_max_abs_logit_diff"],
                         "invariance": max(v[f"{k}_raw"]["invariance_max_abs_logit_diff"].values()),
                         "ablation_changes": v[f"{k}_raw"]["relation_ablation_prediction_changes"]}
                     for k in KEYS})


if __name__ == "__main__":
    main()
