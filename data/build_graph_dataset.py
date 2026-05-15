"""Build graph dataset from SmartBugs contracts using SolidityASTParser.

Sources:
  - data/smartbugs_curated/dataset/{category}/*.sol  (ground-truth labels)
  - data/wild_labels.json                            (Slither-derived labels)

Output:
  - data/graph_dataset/{label}/{stem}.pt             (PyG Data objects)
  - data/graph_manifest.json                         (index of all entries)

Run: python data/build_graph_dataset.py
Stop condition: exits with error if parse success rate < 40%.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.ast_parser import SolidityASTParser

CURATED_DIR = ROOT / "data" / "smartbugs_curated" / "dataset"
WILD_LABELS_FILE = ROOT / "data" / "wild_labels.json"
OUT_DIR = ROOT / "data" / "graph_dataset"
MANIFEST_FILE = ROOT / "data" / "graph_manifest.json"

CURATED_LABEL_MAP = {
    "reentrancy": 1,
    "arithmetic": 2,
    "time_manipulation": 3,
}

MIN_SUCCESS_RATE = 0.40


# ------------------------------------------------------------------
# Path helpers
# ------------------------------------------------------------------

def _wsl_to_windows(path_str: str) -> Path:
    """Convert /mnt/c/... WSL paths to C:\... Windows paths."""
    if path_str.startswith("/mnt/"):
        remainder = path_str[5:]            # strip /mnt/
        parts = remainder.split("/", 1)
        drive = parts[0].upper() + ":"
        rest = parts[1].replace("/", "\\") if len(parts) > 1 else ""
        return Path(drive + "\\" + rest)
    return Path(path_str)


def _resolve_wild_path(path_str: str) -> Path:
    """Return a Path that the current Python runtime can open."""
    p = Path(path_str)
    if p.exists():
        return p
    # Try WSL → Windows conversion
    converted = _wsl_to_windows(path_str)
    return converted


# ------------------------------------------------------------------
# Dataset collection
# ------------------------------------------------------------------

def collect_curated() -> list[tuple[Path, int, str]]:
    """Return (sol_path, label, unique_stem) for curated contracts."""
    entries: list[tuple[Path, int, str]] = []
    if not CURATED_DIR.exists():
        print(f"WARNING: curated dir not found: {CURATED_DIR}")
        return entries
    for cat_dir in sorted(CURATED_DIR.iterdir()):
        if not cat_dir.is_dir():
            continue
        label = CURATED_LABEL_MAP.get(cat_dir.name, 0)
        for sol_file in sorted(cat_dir.glob("*.sol")):
            stem = f"{cat_dir.name}_{sol_file.stem}"
            entries.append((sol_file, label, stem))
    return entries


def collect_wild() -> list[tuple[Path, int, str]]:
    """Return (sol_path, label, unique_stem) for wild contracts."""
    entries: list[tuple[Path, int, str]] = []
    if not WILD_LABELS_FILE.exists():
        print(f"WARNING: {WILD_LABELS_FILE} not found — skipping wild contracts.")
        return entries
    with open(WILD_LABELS_FILE) as f:
        wild_labels: dict[str, int] = json.load(f)
    for path_str, label in wild_labels.items():
        sol_path = _resolve_wild_path(path_str)
        stem = f"wild_{Path(path_str).stem}"
        entries.append((sol_path, label, stem))
    return entries


# ------------------------------------------------------------------
# Main build loop
# ------------------------------------------------------------------

def build():
    parser = SolidityASTParser()
    print(f"AST parser backend: {parser._backend}")

    curated = collect_curated()
    wild = collect_wild()
    all_entries = curated + wild
    print(f"\nTotal files to process: {len(all_entries)} "
          f"({len(curated)} curated + {len(wild)} wild)")

    # Prepare output dirs
    for label in range(4):
        (OUT_DIR / str(label)).mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    attempted = 0
    success = 0
    skipped_io = 0

    # Track stem collisions per label
    seen: dict[tuple[int, str], int] = {}

    for sol_path, label, stem in all_entries:
        attempted += 1
        if attempted % 200 == 0:
            print(f"  [{attempted}/{len(all_entries)}] success so far: {success}")

        parsed = parser.parse_file(str(sol_path))
        if parsed is None:
            skipped_io += 1
            continue

        pyg_data = parser.to_pyg_data(parsed, label, vocab={})

        # Resolve stem collision
        key = (label, stem)
        count = seen.get(key, 0)
        seen[key] = count + 1
        unique_stem = stem if count == 0 else f"{stem}_{count}"

        out_path = OUT_DIR / str(label) / f"{unique_stem}.pt"
        torch.save(pyg_data, str(out_path))

        if parsed["parse_ok"]:
            success += 1

        manifest.append({
            "path": str(out_path),
            "label": label,
            "num_nodes": parsed["num_nodes"],
            "num_edges": parsed["num_edges"],
            "parse_ok": parsed["parse_ok"],
        })

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    total_saved = len(manifest)
    parse_rate = success / attempted if attempted > 0 else 0.0

    class_dist = Counter(e["label"] for e in manifest)
    ok_entries = [e for e in manifest if e["parse_ok"]]
    mean_nodes = (
        sum(e["num_nodes"] for e in ok_entries) / len(ok_entries)
        if ok_entries else 0
    )
    mean_edges = (
        sum(e["num_edges"] for e in ok_entries) / len(ok_entries)
        if ok_entries else 0
    )

    class_names = {0: "clean", 1: "reentrancy", 2: "arithmetic", 3: "time_manipulation"}
    print(f"\n=== Graph Dataset Build Report ===")
    print(f"Total attempted:    {attempted}")
    print(f"Saved (any result): {total_saved}")
    print(f"I/O failures:       {skipped_io}")
    print(f"Parse success:      {success}/{attempted} = {parse_rate*100:.1f}%")
    print(f"Mean nodes (ok):    {mean_nodes:.1f}")
    print(f"Mean edges (ok):    {mean_edges:.1f}")
    print(f"Class distribution (all saved):")
    for lbl in range(4):
        print(f"  {lbl} ({class_names[lbl]:20s}): {class_dist.get(lbl, 0)}")

    # Save manifest
    with open(MANIFEST_FILE, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest saved: {MANIFEST_FILE}")
    print(f"Graph files:    {OUT_DIR}/")

    if parse_rate < MIN_SUCCESS_RATE:
        print(f"\nERROR: parse success rate {parse_rate*100:.1f}% < "
              f"{MIN_SUCCESS_RATE*100:.0f}% threshold. Stopping.", file=sys.stderr)
        sys.exit(1)

    print("\nBuild complete.")


if __name__ == "__main__":
    build()
