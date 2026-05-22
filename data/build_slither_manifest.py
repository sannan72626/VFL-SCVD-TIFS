"""Build function_manifest_slither.json with true function-level labels.

Strategy:
  SolidiFI contracts: name-based labeling
    - function name contains 're_ent'/'reentrance' → label 1 (reentrancy)
    - function name contains 'intou'/'undrflow'     → label 2 (arithmetic)
    - function name contains 'tmstmp'               → label 3 (timestamp)
    - otherwise                                     → label 0 (clean)

  Curated SmartBugs contracts: Slither-based labeling
    - load slither_annotations.json
    - if function appears in Slither results → use Slither label
    - otherwise → label 0 (clean)

  Wild contracts: skipped

Output: data/function_manifest_slither.json
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

MANIFEST_FILE    = ROOT / "data" / "function_manifest.json"
SLITHER_FILE     = ROOT / "data" / "slither_annotations.json"
OUT_FILE         = ROOT / "data" / "function_manifest_slither.json"

# SolidiFI name-based patterns
REENT_RE = re.compile(r're_ent|reentrance', re.I)
ARITH_RE = re.compile(r'intou|undrflow', re.I)
TSTMP_RE = re.compile(r'tmstmp', re.I)


def solidifi_name_label(fn_name: str) -> int:
    if ARITH_RE.search(fn_name):
        return 2
    if REENT_RE.search(fn_name):
        return 1
    if TSTMP_RE.search(fn_name):
        return 3
    return 0


def main():
    with open(MANIFEST_FILE) as f:
        all_entries = json.load(f)

    # Load Slither annotations (may not exist yet for full run)
    slither: dict[str, dict[str, int]] = {}
    if SLITHER_FILE.exists():
        with open(SLITHER_FILE) as f:
            slither = json.load(f)
        print(f"Slither annotations loaded: {len(slither)} contracts")
    else:
        print("WARNING: slither_annotations.json not found — curated contracts get label=0")

    new_manifest = []
    stats = {
        "solidifi_name_labeled":  0,
        "slither_labeled":        0,
        "slither_verified_clean": 0,
        "wild_skipped":           0,
        "parse_fail_skipped":     0,
    }

    for entry in all_entries:
        if not entry.get("parse_ok", True):
            stats["parse_fail_skipped"] += 1
            continue

        stem = entry.get("contract_stem", "")
        fn   = entry.get("function_name", "")

        # Skip wild contracts
        if stem.startswith("wild_"):
            stats["wild_skipped"] += 1
            continue

        orig_label = entry.get("label", 0)

        # For label=0 SolidiFI contracts (TOD, Unchecked-Send, etc.), don't
        # promote to a vulnerability class via incidental Slither findings.
        if stem.startswith("solidifi_") and orig_label == 0:
            new_label = solidifi_name_label(fn)   # always 0 for clean-named fns
            stats["solidifi_name_labeled"] += 1
        # Prefer Slither annotation when available
        elif stem in slither:
            slither_fns = slither[stem]   # {fn_name: label}
            if fn in slither_fns:
                new_label = slither_fns[fn]
                stats["slither_labeled"] += 1
            else:
                # Slither analyzed this contract but didn't flag fn →
                # for SolidiFI fall back to name-based; for curated → clean
                if stem.startswith("solidifi_"):
                    new_label = solidifi_name_label(fn)
                    stats["solidifi_name_labeled"] += 1
                else:
                    new_label = 0
                    stats["slither_verified_clean"] += 1
        elif stem.startswith("solidifi_"):
            # No Slither annotation for this SolidiFI contract → name-based
            new_label = solidifi_name_label(fn)
            stats["solidifi_name_labeled"] += 1
        else:
            # Curated, no Slither annotation → clean
            new_label = 0
            stats["slither_verified_clean"] += 1

        new_entry = dict(entry)
        new_entry["label"]          = new_label
        new_entry["original_label"] = entry["label"]
        new_manifest.append(new_entry)

    dist = Counter(e["label"] for e in new_manifest)
    orig_dist = Counter(e["original_label"] for e in new_manifest)

    print(f"\nTotal entries: {len(new_manifest)}")
    print(f"Stats: {stats}")
    print(f"\nOriginal label dist: {dict(orig_dist)}")
    print(f"New label dist:      {dict(dist)}")
    changed = sum(1 for e in new_manifest if e["label"] != e["original_label"])
    print(f"Relabeled:           {changed} ({100*changed/len(new_manifest):.1f}%)")

    with open(OUT_FILE, "w") as f:
        json.dump(new_manifest, f, indent=2)
    print(f"\nSaved: {OUT_FILE}")


if __name__ == "__main__":
    main()
