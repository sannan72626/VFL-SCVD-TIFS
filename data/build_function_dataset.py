"""Build function-level graph dataset from SmartBugs + SolidiFI contracts.

Each Solidity function becomes one PyG Data object (BAST-style).
This multiplies the dataset size ~20-40x compared to contract-level parsing.

Sources (reads existing .sol files via manifests):
  - data/graph_manifest.json        (SmartBugs curated + wild, 2411 contracts)
  - data/solidifi_manifest.json     (SolidiFI benchmark, 350 contracts)

Output:
  - data/function_graph_dataset/{label}/{stem}_fn{i}.pt
  - data/function_manifest.json   (one entry per function)

Run: python data/build_function_dataset.py [--solidifi-only] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.ast_parser import SolidityASTParser
from src.source_registry import UnresolvedSource, resolve_stem

CONTRACT_MANIFEST  = ROOT / "data" / "graph_manifest.json"
SOLIDIFI_MANIFEST  = ROOT / "data" / "solidifi_manifest.json"
OUT_DIR            = ROOT / "data" / "function_graph_dataset"
FUNCTION_MANIFEST  = ROOT / "data" / "function_manifest.json"

# SolidiFI buggy_contracts directory (try both WSL and Windows paths)
_SOLIDIFI_REPO_CANDIDATES = [
    ROOT / "data" / "solidifi_repo" / "buggy_contracts",
    Path("/mnt/c/Users/engrs/Downloads/files_extracted/slice_a_vfl_scvd/data/solidifi_repo/buggy_contracts"),
]

# SolidiFI and SmartBugs curated stems are resolved by exact category identity
# (src/source_registry.resolve_stem). The previous resolver tried the
# label-mapped directory and then every directory, so the label-0 categories
# (TOD, Unchecked-Send, Unhandled-Exceptions, tx.origin) parsed
# Overflow-Underflow/buggy_<N>.sol, and curated stems whose category contains
# "_" (access_control, time_manipulation, ...) were silently dropped.

def _find_solidifi_repo() -> Path | None:
    for p in _SOLIDIFI_REPO_CANDIDATES:
        if p.exists():
            return p
    return None

# Minimum nodes per function graph (skip trivial 1-2 node functions)
MIN_FN_NODES = 3


def _wsl_to_windows(path_str: str) -> Path:
    if path_str.startswith("/mnt/"):
        remainder = path_str[5:]
        parts = remainder.split("/", 1)
        drive = parts[0].upper() + ":"
        rest  = parts[1].replace("/", "\\") if len(parts) > 1 else ""
        return Path(drive + "\\" + rest)
    return Path(path_str)


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    return _wsl_to_windows(path_str)


def load_contract_manifest(json_path: Path) -> list[dict]:
    if not json_path.exists():
        return []
    with open(json_path) as f:
        entries = json.load(f)
    # Each entry needs: {sol_path, label, stem}
    # graph_manifest.json has {path (to .pt), label, ...} — we need the .sol source
    # solidifi_manifest.json may have {sol_path, label, stem}
    return [e for e in entries if e.get("parse_ok", True)]


def _stem_of(path_str: str) -> str:
    """File stem of a manifest path written on either Windows or POSIX."""
    name = path_str.replace("\\", "/").rsplit("/", 1)[-1]
    return name[:-3] if name.endswith(".pt") else Path(name).stem


def resolve_sol_path(entry: dict, solidifi_repo: Path | None = None) -> Path | None:
    """Try to get the source .sol file from a manifest entry."""
    # solidifi_manifest has "sol_path"
    if "sol_path" in entry:
        p = _resolve(entry["sol_path"])
        return p if p.exists() else None

    stem    = _stem_of(entry.get("path", ""))
    label   = entry.get("label", 0)

    # SolidiFI: stem like "overflow_underflow_buggy_1" -> Overflow-Underflow/buggy_1.sol only
    if solidifi_repo is not None and "buggy_" in stem:
        try:
            return resolve_stem(f"solidifi_{stem}").abspath
        except UnresolvedSource:
            return None

    # Wild: original path in wild_labels.json
    if stem.startswith("wild_"):
        wild_labels_file = ROOT / "data" / "wild_labels.json"
        if wild_labels_file.exists():
            with open(wild_labels_file) as f:
                wild_labels = json.load(f)
            hex_name = stem[5:]
            for path_str, lbl in wild_labels.items():
                if Path(path_str).stem == hex_name and lbl == label:
                    p = _resolve(path_str)
                    return p if p.exists() else None
        return None

    # Curated: stem = "{category}_{filename}", category may itself contain "_"
    try:
        return resolve_stem(stem).abspath
    except UnresolvedSource:
        return None


def build(limit: int = 0, solidifi_only: bool = False):
    parser = SolidityASTParser()
    print(f"Backend: {parser._backend}")
    print(f"Feature dim: {parser.FEATURE_DIM}")

    for label in range(4):
        (OUT_DIR / str(label)).mkdir(parents=True, exist_ok=True)

    # Collect source entries
    sources: list[tuple[Path, int, str]] = []  # (sol_path, label, base_stem)
    unresolved: list[str] = []

    solidifi_repo = _find_solidifi_repo()
    if solidifi_repo:
        print(f"SolidiFI repo: {solidifi_repo}")
    else:
        print("SolidiFI repo not found — SolidiFI will be skipped")

    if not solidifi_only:
        entries = load_contract_manifest(CONTRACT_MANIFEST)
        print(f"Contract manifest: {len(entries)} entries")
        for e in entries:
            sol_path = resolve_sol_path(e)
            if sol_path is None:
                unresolved.append(e.get("path", ""))
                continue
            stem = _stem_of(e.get("path", "")) or sol_path.stem
            sources.append((sol_path, e["label"], stem))

    if SOLIDIFI_MANIFEST.exists() and solidifi_repo is not None:
        sf_entries = load_contract_manifest(SOLIDIFI_MANIFEST)
        print(f"SolidiFI manifest: {len(sf_entries)} entries")
        for e in sf_entries:
            sol_path = resolve_sol_path(e, solidifi_repo)
            if sol_path is None:
                unresolved.append(e.get("path", ""))
                continue
            stem = _stem_of(e.get("path", "")) or sol_path.stem
            sources.append((sol_path, e["label"], f"solidifi_{stem}"))
    elif not SOLIDIFI_MANIFEST.exists():
        print("SolidiFI manifest not found — skipping")

    if limit > 0:
        sources = sources[:limit]

    print(f"\nUnresolved manifest entries (skipped, not substituted): {len(unresolved)}")
    for u in unresolved[:20]:
        print(f"  {u}")
    print(f"\nTotal source contracts to process: {len(sources)}")
    print("Building function-level graphs ...\n")
    sys.stdout.flush()

    manifest: list[dict] = []
    seen_stems: dict[tuple[int, str], int] = {}
    attempted = total_fns = skipped_io = skipped_small = 0

    for sol_path, label, base_stem in sources:
        attempted += 1
        if attempted % 200 == 0:
            print(f"  [{attempted}/{len(sources)}] functions so far: {total_fns}")
            sys.stdout.flush()

        fn_dicts = parser.parse_functions(str(sol_path))
        if not fn_dicts:
            skipped_io += 1
            continue

        for fn_dict in fn_dicts:
            if fn_dict["num_nodes"] < MIN_FN_NODES:
                skipped_small += 1
                continue

            # Build unique stem
            fn_name = fn_dict.get("function_name", "fn")
            fn_idx  = fn_dict.get("fn_index", 0)
            raw_stem = f"{base_stem}_fn{fn_idx}_{fn_name}"[:120]

            key = (label, raw_stem)
            count = seen_stems.get(key, 0)
            seen_stems[key] = count + 1
            unique_stem = raw_stem if count == 0 else f"{raw_stem}_{count}"

            out_path = OUT_DIR / str(label) / f"{unique_stem}.pt"
            try:
                data = parser.to_pyg_data_function(fn_dict, label)
                torch.save(data, str(out_path))
            except Exception as exc:
                print(f"  WARN: failed to save {out_path.name}: {exc}")
                continue

            manifest.append({
                "path":          str(out_path),
                "label":         label,
                "num_nodes":     fn_dict["num_nodes"],
                "num_edges":     fn_dict["num_edges"],
                "parse_ok":      fn_dict["parse_ok"],
                "function_name": fn_dict.get("function_name", ""),
                "contract_stem": base_stem,
            })
            total_fns += 1

    # Report
    dist = Counter(e["label"] for e in manifest)
    ok   = sum(1 for e in manifest if e["parse_ok"])
    label_names = {0: "clean", 1: "reentrancy", 2: "arithmetic", 3: "timestamp"}

    print(f"\n=== Function Graph Dataset Build Report ===")
    print(f"Source contracts:     {attempted}")
    print(f"I/O failures:         {skipped_io}")
    print(f"Trivial fns skipped:  {skipped_small}")
    print(f"Functions saved:      {total_fns}")
    print(f"Parse OK:             {ok}/{total_fns}")
    print(f"Class distribution:")
    for lbl in range(4):
        print(f"  {lbl} ({label_names[lbl]:12s}): {dist.get(lbl, 0)}")

    with open(FUNCTION_MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest saved: {FUNCTION_MANIFEST}")
    print(f"Graph files:    {OUT_DIR}/")
    print("\nBuild complete.")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--solidifi-only", action="store_true",
                   help="Only process SolidiFI contracts")
    p.add_argument("--limit", type=int, default=0,
                   help="Limit number of source contracts (0 = all)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build(limit=args.limit, solidifi_only=args.solidifi_only)
