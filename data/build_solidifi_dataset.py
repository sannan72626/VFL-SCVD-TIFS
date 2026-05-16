"""Build graph dataset from SolidiFI-benchmark contracts.

Sources:
  data/solidifi_repo/buggy_contracts/{category}/*.sol

Label mapping (aligned with SmartBugs graph dataset):
  Re-entrancy/         -> 1
  Overflow-Underflow/  -> 2  (integer overflow + underflow)
  Timestamp-Dependency -> 3
  everything else      -> 0  (TOD, Unchecked-Send, Unhandled-Exceptions, tx.origin)

Output:
  data/solidifi_graph_dataset/{label}/{stem}.pt  (PyG Data objects)
  data/solidifi_manifest.json                    (index of all entries)

Run: python data/build_solidifi_dataset.py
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

SOLIDIFI_DIR = ROOT / "data" / "solidifi_repo" / "buggy_contracts"
OUT_DIR      = ROOT / "data" / "solidifi_graph_dataset"
MANIFEST_FILE = ROOT / "data" / "solidifi_manifest.json"

LABEL_MAP = {
    "re-entrancy":          1,
    "overflow-underflow":   2,
    "timestamp-dependency": 3,
    # TOD, unchecked-send, unhandled-exceptions, tx.origin -> 0
}

MIN_SUCCESS_RATE = 0.40


def collect_solidifi() -> list[tuple[Path, int, str]]:
    entries: list[tuple[Path, int, str]] = []
    if not SOLIDIFI_DIR.exists():
        print(f"ERROR: SolidiFI dir not found: {SOLIDIFI_DIR}")
        sys.exit(1)
    for cat_dir in sorted(SOLIDIFI_DIR.iterdir()):
        if not cat_dir.is_dir():
            continue
        label = LABEL_MAP.get(cat_dir.name.lower(), 0)
        for sol_file in sorted(cat_dir.glob("*.sol")):
            stem = f"{cat_dir.name.lower().replace('-','_')}_{sol_file.stem}"
            entries.append((sol_file, label, stem))
    return entries


def build():
    parser = SolidityASTParser()
    print(f"AST parser backend: {parser._backend}")

    all_entries = collect_solidifi()
    print(f"\nTotal SolidiFI files: {len(all_entries)}")
    category_counts = Counter()
    for _, label, stem in all_entries:
        cat = "_".join(stem.split("_")[:-1])
        category_counts[cat] += 1
    for cat, n in sorted(category_counts.items()):
        label = next((lb for _, lb, s in all_entries if s.startswith(cat)), "?")
        print(f"  {cat:35s}: {n:3d}  ->  label {label}")

    for label in range(4):
        (OUT_DIR / str(label)).mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    attempted = 0
    success = 0
    skipped_io = 0
    seen: dict[tuple[int, str], int] = {}

    for sol_path, label, stem in all_entries:
        attempted += 1

        parsed = parser.parse_file(str(sol_path))
        if parsed is None:
            skipped_io += 1
            continue

        pyg_data = parser.to_pyg_data(parsed, label, vocab={})

        key = (label, stem)
        count = seen.get(key, 0)
        seen[key] = count + 1
        unique_stem = stem if count == 0 else f"{stem}_{count}"

        out_path = OUT_DIR / str(label) / f"{unique_stem}.pt"
        torch.save(pyg_data, str(out_path))

        if parsed["parse_ok"]:
            success += 1

        manifest.append({
            "path":      str(out_path),
            "label":     label,
            "num_nodes": parsed["num_nodes"],
            "num_edges": parsed["num_edges"],
            "parse_ok":  parsed["parse_ok"],
        })

    parse_rate = success / attempted if attempted > 0 else 0.0
    class_dist = Counter(e["label"] for e in manifest)
    ok_entries = [e for e in manifest if e["parse_ok"]]
    mean_nodes = sum(e["num_nodes"] for e in ok_entries) / len(ok_entries) if ok_entries else 0
    mean_edges = sum(e["num_edges"] for e in ok_entries) / len(ok_entries) if ok_entries else 0

    class_names = {0: "other/clean", 1: "reentrancy", 2: "overflow", 3: "timestamp"}
    print(f"\n=== SolidiFI Dataset Build Report ===")
    print(f"Total attempted:    {attempted}")
    print(f"Saved (any):        {len(manifest)}")
    print(f"I/O failures:       {skipped_io}")
    print(f"Parse success:      {success}/{attempted} = {parse_rate*100:.1f}%")
    print(f"Mean nodes (ok):    {mean_nodes:.1f}")
    print(f"Mean edges (ok):    {mean_edges:.1f}")
    print(f"Class distribution:")
    for lbl in range(4):
        print(f"  {lbl} ({class_names[lbl]:15s}): {class_dist.get(lbl, 0)}")

    with open(MANIFEST_FILE, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest saved: {MANIFEST_FILE}  ({len(manifest)} entries)")
    print(f"Graph files:    {OUT_DIR}/")

    if parse_rate < MIN_SUCCESS_RATE:
        print(f"\nWARNING: parse success {parse_rate*100:.1f}% < {MIN_SUCCESS_RATE*100:.0f}%",
              file=sys.stderr)

    # Summary for use in cross-dataset experiment
    summary = {
        "total": attempted,
        "saved": len(manifest),
        "parse_ok": success,
        "parse_rate": round(parse_rate, 4),
        "class_distribution": {str(k): class_dist.get(k, 0) for k in range(4)},
        "mean_nodes": round(mean_nodes, 1),
        "mean_edges": round(mean_edges, 1),
    }
    with open(ROOT / "data" / "solidifi_build_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Build complete.")


if __name__ == "__main__":
    build()
