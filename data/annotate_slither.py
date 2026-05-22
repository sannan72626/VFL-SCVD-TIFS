"""Run Slither on dataset contracts and extract function-level vulnerability labels.

Outputs: data/slither_annotations.json
  {contract_stem: {function_name: label, ...}}

Label mapping:
  0 = clean (no relevant detector triggered)
  1 = reentrancy  (reentrancy-eth, reentrancy-no-eth, token-reentrancy)
  2 = arithmetic  (divide-before-multiply, incorrect-unary, integer-overflow-related)
  3 = timestamp   (timestamp)

Strategy:
  - Curated + SolidiFI contracts: run Slither with correct solc version
  - Wild contracts: skipped (too many compilation failures)

Usage:
  python data/annotate_slither.py [--limit N] [--skip-wild]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data.build_function_dataset import resolve_sol_path, _find_solidifi_repo

# Detector → label mapping
REENTRANCY_CHECKS = {
    "reentrancy-eth", "reentrancy-no-eth", "reentrancy-benign",
    "token-reentrancy", "reentrancy-unlimited-gas", "reentrancy-events",
}
ARITHMETIC_CHECKS = {
    "divide-before-multiply", "incorrect-unary", "integer-overflow",
    "tautology", "incorrect-exp",
}
TIMESTAMP_CHECKS = {"timestamp", "weak-prng"}

PRAGMA_RE = re.compile(r"pragma\s+solidity\s+[^0-9]*([0-9]+\.[0-9]+\.[0-9]+)")

# Solc versions to try for each major.minor range
SOLC_FALLBACKS = {
    "0.4": "0.4.26",
    "0.5": "0.5.17",
    "0.6": "0.6.12",
    "0.7": "0.7.6",
    "0.8": "0.8.20",
}


def detect_solc_version(sol_path: Path) -> str:
    """Read pragma and return a best-match solc version string."""
    try:
        text = sol_path.read_text(errors="ignore")
    except Exception:
        return "0.8.20"
    m = PRAGMA_RE.search(text)
    if not m:
        return "0.8.20"
    ver = m.group(1)
    major_minor = ".".join(ver.split(".")[:2])
    return SOLC_FALLBACKS.get(major_minor, ver)


def ensure_solc(version: str) -> bool:
    """Install solc version if not present. Returns True on success."""
    result = subprocess.run(
        ["solc-select", "install", version],
        capture_output=True, text=True
    )
    if result.returncode != 0 and "already installed" not in result.stdout + result.stderr:
        return False
    subprocess.run(["solc-select", "use", version], capture_output=True)
    return True


SLITHER_BIN = str(Path.home() / ".local" / "bin" / "slither")
if not Path(SLITHER_BIN).exists():
    SLITHER_BIN = "slither"  # fall back to PATH

def run_slither(sol_path: Path, timeout: int = 60) -> dict:
    """Run Slither and return parsed JSON output dict, or {} on failure."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_path = tmp.name
    # Slither refuses to write to an existing file — delete the pre-created temp first
    os.unlink(out_path)
    try:
        env = os.environ.copy()
        env["PATH"] = f"{Path.home() / '.local' / 'bin'}:{env.get('PATH','')}"
        subprocess.run(
            [SLITHER_BIN, str(sol_path), "--json", out_path],
            capture_output=True, text=True, timeout=timeout,
            cwd=str(ROOT), env=env,
        )
        if Path(out_path).exists():
            with open(out_path) as f:
                return json.load(f)
    except (subprocess.TimeoutExpired, Exception):
        pass
    finally:
        if Path(out_path).exists():
            os.unlink(out_path)
    return {}


def extract_function_labels(slither_output: dict) -> dict[str, int]:
    """Extract {function_name: label} from Slither JSON output."""
    fn_labels: dict[str, int] = {}
    detectors = slither_output.get("results", {}).get("detectors", [])
    for det in detectors:
        check = det.get("check", "")
        if check in REENTRANCY_CHECKS:
            label = 1
        elif check in ARITHMETIC_CHECKS:
            label = 2
        elif check in TIMESTAMP_CHECKS:
            label = 3
        else:
            continue
        for elem in det.get("elements", []):
            if elem.get("type") == "function":
                fn_name = elem["name"]
                # Take highest-priority label if multiple apply
                if fn_name not in fn_labels or fn_labels[fn_name] < label:
                    fn_labels[fn_name] = label
    return fn_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="Max contracts to process (0=all)")
    ap.add_argument("--skip-wild", action="store_true", default=True,
                    help="Skip wild contracts (default: True)")
    ap.add_argument("--include-wild", action="store_true",
                    help="Include wild contracts (slow, many failures)")
    ap.add_argument("--timeout", type=int, default=90, help="Slither timeout per contract")
    ap.add_argument("--out", default="data/slither_annotations.json")
    args = ap.parse_args()

    skip_wild = args.skip_wild and not args.include_wild

    with open(ROOT / "data" / "function_manifest.json") as f:
        entries = [e for e in json.load(f) if e.get("parse_ok")]

    solidifi_repo = _find_solidifi_repo()

    # Get unique contract stems
    seen: dict[str, dict] = {}
    for e in entries:
        stem = e["contract_stem"]
        if stem not in seen:
            seen[stem] = {"label": e["label"], "sol": None}

    # Resolve sol paths
    for stem, info in seen.items():
        fake = {"path": f"/tmp/{stem}.pt", "label": info["label"]}
        sol = resolve_sol_path(fake, solidifi_repo)
        if sol and sol.exists():
            info["sol"] = sol

    # Filter to annotatable contracts
    to_run = []
    for stem, info in seen.items():
        if info["sol"] is None:
            continue
        if skip_wild and stem.startswith("wild_"):
            continue
        to_run.append((stem, info))

    if args.limit > 0:
        to_run = to_run[:args.limit]

    print(f"Contracts to annotate: {len(to_run)}")
    print(f"Skip wild: {skip_wild}")

    annotations: dict[str, dict] = {}
    ok, failed, timeout_count = 0, 0, 0
    installed_versions: set[str] = set()

    for i, (stem, info) in enumerate(to_run):
        sol_path: Path = info["sol"]
        print(f"[{i+1}/{len(to_run)}] {stem[:50]} ...", end=" ", flush=True)

        # Detect and switch solc version
        solc_ver = detect_solc_version(sol_path)
        if solc_ver not in installed_versions:
            if ensure_solc(solc_ver):
                installed_versions.add(solc_ver)
            else:
                print(f"SKIP (solc {solc_ver} install failed)")
                failed += 1
                continue

        # Run Slither
        output = run_slither(sol_path, timeout=args.timeout)

        if not output.get("success") and not output.get("results"):
            print("FAIL")
            failed += 1
            continue

        fn_labels = extract_function_labels(output)
        annotations[stem] = fn_labels
        ok += 1
        n_vuln = sum(1 for v in fn_labels.values() if v > 0)
        print(f"OK  {len(fn_labels)} fns  {n_vuln} vulnerable")

    print(f"\nDone: {ok} ok, {failed} failed, {timeout_count} timeout")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(annotations, f, indent=2)
    print(f"Saved: {out_path}")

    # Summary stats
    total_fns = sum(len(v) for v in annotations.values())
    total_vuln = sum(sum(1 for lbl in v.values() if lbl > 0) for v in annotations.values())
    print(f"Total functions annotated: {total_fns}")
    print(f"Total vulnerable functions: {total_vuln} ({100*total_vuln/max(total_fns,1):.1f}%)")


if __name__ == "__main__":
    main()
