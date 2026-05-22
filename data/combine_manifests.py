"""Combine curated (WSL) + wild (Windows) graph datasets into a unified manifest.

Run after build_wild_graphs.py completes.

Steps:
  1. Reads existing curated manifest entries (graph_manifest.json already points to WSL paths)
  2. Reads wild_manifest_windows.json from Windows build output
  3. Copies wild .pt files from Windows to WSL data/graph_dataset/{label}/
  4. Writes combined data/graph_manifest.json with WSL-native paths
"""
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent.parent
WSL_GRAPH_DIR = ROOT / "data" / "graph_dataset"
CURATED_MANIFEST = ROOT / "data" / "graph_manifest.json"
WILD_WINDOWS_MANIFEST = Path("/mnt/c/Users/engrs/Downloads/files_extracted/slice_a_vfl_scvd/data/wild_manifest_windows.json")
WILD_WINDOWS_GRAPH_DIR = Path("/mnt/c/Users/engrs/Downloads/files_extracted/slice_a_vfl_scvd/data/graph_dataset_wild")
COMBINED_MANIFEST = ROOT / "data" / "graph_manifest.json"


def main():
    # --- Load curated entries (already have WSL paths) ---
    with open(CURATED_MANIFEST) as f:
        curated = json.load(f)
    print(f"Curated entries: {len(curated)}")

    # Remap Windows paths to WSL paths for curated entries
    WIN_PREFIX = r"C:\Users\engrs\Downloads\files_extracted\slice_a_vfl_scvd\data\graph_dataset"
    for e in curated:
        p = e["path"]
        if p.startswith(WIN_PREFIX):
            # e.g. C:\...\graph_dataset\0\foo.pt -> /home/.../data/graph_dataset/0/foo.pt
            tail = p[len(WIN_PREFIX):].replace("\\", "/").lstrip("/")
            e["path"] = str(WSL_GRAPH_DIR / tail)

    ok = sum(1 for e in curated if Path(e["path"]).exists())
    print(f"  Curated .pt files accessible in WSL: {ok}/{len(curated)}")
    if ok == 0:
        print("ERROR: Curated graphs not found in WSL. Run copy step first.")
        sys.exit(1)

    # --- Load wild manifest ---
    if not WILD_WINDOWS_MANIFEST.exists():
        print(f"ERROR: Wild manifest not found: {WILD_WINDOWS_MANIFEST}")
        sys.exit(1)
    with open(WILD_WINDOWS_MANIFEST) as f:
        wild_windows = json.load(f)
    print(f"Wild entries from Windows build: {len(wild_windows)}")

    # --- Copy wild .pt files from Windows to WSL ---
    wild_entries = []
    copied = skipped = 0
    for e in wild_windows:
        win_path = Path(e["windows_path"])
        label = e["label"]
        stem = e["stem"]
        wsl_path = WSL_GRAPH_DIR / str(label) / f"{stem}.pt"

        if wsl_path.exists():
            skipped += 1
        else:
            if not win_path.exists():
                continue
            shutil.copy2(str(win_path), str(wsl_path))
            copied += 1

        wild_entries.append({
            "path": str(wsl_path),
            "label": label,
            "num_nodes": e["num_nodes"],
            "num_edges": e["num_edges"],
            "parse_ok": e["parse_ok"],
        })

    print(f"  Wild .pt files: {copied} copied, {skipped} already present")

    # --- Combine ---
    combined = curated + wild_entries
    print(f"\nCombined total: {len(combined)}")
    dist = Counter(e["label"] for e in combined)
    ok_all = sum(1 for e in combined if e["parse_ok"])
    print(f"Parse OK: {ok_all}/{len(combined)}")
    print("Class distribution:")
    labels = {0: "clean", 1: "reentrancy", 2: "arithmetic", 3: "time_manipulation"}
    for lbl in range(4):
        print(f"  {lbl} ({labels[lbl]:20s}): {dist.get(lbl, 0)}")

    with open(COMBINED_MANIFEST, "w") as f:
        json.dump(combined, f, indent=2)
    print(f"\nCombined manifest saved: {COMBINED_MANIFEST}")


if __name__ == "__main__":
    main()
