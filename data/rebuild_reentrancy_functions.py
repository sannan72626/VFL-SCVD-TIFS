"""Rebuild function graphs for SolidiFI Re-entrancy contracts.

The original build_function_dataset.py mapped solidifi_re_entrancy_* stems
to tx.origin sol files due to a wrong directory name ('Reentrancy' vs 'Re-entrancy').
This script rebuilds only the re-entrancy portion correctly.

Steps:
  1. Parse each Re-entrancy/buggy_N.sol file
  2. Save .pt graphs to function_graph_dataset/1/
  3. Remove stale solidifi_re_entrancy entries from function_manifest.json
  4. Append new correct entries

Run: python data/rebuild_reentrancy_functions.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.ast_parser import SolidityASTParser

RE_ENTRANCY_DIR = ROOT / "data" / "solidifi_repo" / "buggy_contracts" / "Re-entrancy"
OUT_DIR         = ROOT / "data" / "function_graph_dataset" / "1"
MANIFEST_FILE   = ROOT / "data" / "function_manifest.json"

LABEL = 1   # reentrancy
MIN_FN_NODES = 3


def main():
    if not RE_ENTRANCY_DIR.exists():
        print(f"ERROR: {RE_ENTRANCY_DIR} not found")
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sol_files = sorted(RE_ENTRANCY_DIR.glob("buggy_*.sol"))
    print(f"Re-entrancy contracts to rebuild: {len(sol_files)}")

    parser = SolidityASTParser()
    print(f"Parser feature_dim={parser.FEATURE_DIM}")

    # Remove old re_entrancy entries from manifest
    with open(MANIFEST_FILE) as f:
        old_manifest = json.load(f)

    old_re = [e for e in old_manifest if "solidifi_re_entrancy" in e.get("contract_stem", "")]
    keep   = [e for e in old_manifest if "solidifi_re_entrancy" not in e.get("contract_stem", "")]
    print(f"Removing {len(old_re)} stale re_entrancy manifest entries")

    # Delete stale .pt files
    stale_deleted = 0
    for e in old_re:
        pt = Path(e.get("path", ""))
        if pt.exists():
            pt.unlink()
            stale_deleted += 1
    print(f"Deleted {stale_deleted} stale .pt files")

    new_entries = []
    total_fns = 0
    skipped_small = 0
    failed_contracts = 0

    for sol_path in sol_files:
        stem = f"solidifi_re_entrancy_{sol_path.stem}"   # e.g. solidifi_re_entrancy_buggy_1
        try:
            fn_dicts = parser.parse_functions(str(sol_path))
        except Exception as exc:
            print(f"  PARSE FAIL {sol_path.name}: {exc}")
            failed_contracts += 1
            continue

        if not fn_dicts:
            print(f"  NO FUNCTIONS: {sol_path.name}")
            failed_contracts += 1
            continue

        saved_this = 0
        seen_stems: dict[str, int] = {}
        for fn_dict in fn_dicts:
            if fn_dict["num_nodes"] < MIN_FN_NODES:
                skipped_small += 1
                continue

            fn_name = fn_dict.get("function_name", "fn")
            fn_idx  = fn_dict.get("fn_index", 0)
            raw_stem = f"{stem}_fn{fn_idx}_{fn_name}"[:120]
            count = seen_stems.get(raw_stem, 0)
            seen_stems[raw_stem] = count + 1
            unique_stem = raw_stem if count == 0 else f"{raw_stem}_{count}"

            out_path = OUT_DIR / f"{unique_stem}.pt"
            try:
                data = parser.to_pyg_data_function(fn_dict, LABEL)
                torch.save(data, str(out_path))
            except Exception as exc:
                print(f"  WARN save failed {out_path.name}: {exc}")
                continue

            new_entries.append({
                "path":          str(out_path),
                "label":         LABEL,
                "contract_stem": stem,
                "function_name": fn_name,
                "parse_ok":      fn_dict.get("parse_ok", True),
            })
            saved_this += 1
            total_fns += 1

        print(f"  {sol_path.name}: {saved_this} functions")

    print(f"\nNew entries: {total_fns}  skipped_small: {skipped_small}  failed: {failed_contracts}")

    # Merge and save manifest
    merged = keep + new_entries
    with open(MANIFEST_FILE, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"Manifest updated: {len(old_manifest)} -> {len(merged)} entries")
    print(f"  Removed: {len(old_re)}  Added: {len(new_entries)}")

    label_dist = Counter(e["label"] for e in merged if e.get("parse_ok"))
    print(f"New label distribution: {dict(label_dist)}")


if __name__ == "__main__":
    main()
