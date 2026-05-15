"""
Label SmartBugs-Wild contracts using Slither.
Uses subprocess grep for fast pre-filtering (avoids slow per-file I/O on /mnt/c/).
Uses Slither Python API via subprocess to avoid pkg_resources conflict.
Labels: 0=clean, 1=reentrancy, 2=arithmetic, 3=time_manipulation

Usage:
    python data/label_wild.py           # fresh run
    python data/label_wild.py --resume  # skip already-labeled files, add new ones
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
WILD_DIR = ROOT / "data" / "smartbugs_wild" / "contracts"
OUT_FILE = ROOT / "data" / "wild_labels.json"

SOLC_04 = "/home/sannan/.solcx/solc-v0.4.25"
SOLC_08 = "/home/sannan/.solcx/solc-v0.8.20"

REENTRANCY_CHECKS = {
    "reentrancy-eth", "reentrancy-no-eth", "reentrancy-benign",
    "reentrancy-events", "reentrancy-unlimited-gas",
}
ARITHMETIC_CHECKS = {
    "integer-overflow", "integer-underflow", "divide-before-multiply",
    "tainted-external-call-gas",
}
TIME_CHECKS = {"weak-prng", "timestamp"}

TIMEOUT_SEC = 12
MAX_FILES = 3000        # target total labeled files (new + existing)
N_WORKERS = 4
SIZE_LIMIT_BYTES = 15_000   # skip large contracts that will timeout
POOL_SIZE = 12_000          # how many small files to draw candidates from


SLITHER_CODE = """
import warnings, sys
warnings.filterwarnings('ignore')
import pkg_resources as _p
_orig = _p.require
def _noop(*a, **k):
    try: return _orig(*a, **k)
    except Exception: return [type('V', (), {{'version': '0'}})()]
_p.require = _noop
sys.argv = ['slither', '--json', '-', '--solc', {solc!r}, {path!r}]
from slither.__main__ import main
main()
"""


def run_slither(path: str, solc: str) -> list[str] | None:
    code = SLITHER_CODE.format(solc=solc, path=path)
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, timeout=TIMEOUT_SEC,
        )
        stdout = result.stdout.decode(errors="ignore").strip()
        if not stdout:
            return None
        data = json.loads(stdout)
        if not data.get("success", False):
            return None
        return [d["check"] for d in data.get("results", {}).get("detectors", [])]
    except Exception:
        return None


def classify(checks: list[str]) -> int:
    s = set(checks)
    if s & REENTRANCY_CHECKS:
        return 1
    if s & ARITHMETIC_CHECKS:
        return 2
    if s & TIME_CHECKS:
        return 3
    return 0


def analyze(args: tuple[str, str]) -> tuple[str, int | None]:
    path, solc = args
    checks = run_slither(path, solc)
    if checks is None:
        return path, None
    return path, classify(checks)


def assign_solc(path: str) -> str:
    # ~85% of wild contracts are 0.4.x; use SOLC_04 for all.
    return SOLC_04


def grep_on_pool(pattern: str, pool: list[str], max_results: int) -> list[str]:
    matched: list[str] = []
    CHUNK = 500
    for i in range(0, len(pool), CHUNK):
        chunk = pool[i: i + CHUNK]
        r = subprocess.run(
            ["grep", "-lF", pattern] + chunk,
            capture_output=True, text=True, timeout=60,
        )
        matched.extend(p.strip() for p in r.stdout.splitlines() if p.strip())
        if len(matched) >= max_results:
            break
    return matched[:max_results]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true",
                        help="Load existing wild_labels.json and skip already-labeled files")
    args = parser.parse_args()

    print(f"Wild contracts dir: {WILD_DIR}")

    # --- Phase 1: load existing labels ---
    labels: dict[str, int] = {}
    if args.resume and OUT_FILE.exists():
        with open(OUT_FILE) as f:
            labels = json.load(f)
        print(f"Resuming: loaded {len(labels)} existing labels.")
    elif OUT_FILE.exists() and not args.resume:
        print(f"Note: {OUT_FILE} exists but --resume not given; starting fresh.")

    already_labeled = set(labels.keys())
    need = MAX_FILES - len(labels)
    if need <= 0:
        print(f"Already have {len(labels)} labels (>= MAX_FILES={MAX_FILES}). Nothing to do.")
        return

    print(f"Need {need} more labels to reach MAX_FILES={MAX_FILES}.")

    # --- Phase 2: grep-based pre-filtering ---
    print("\nPhase 2: grep pre-filter ...")
    print("  Listing small contracts with find ...", flush=True)
    find_r = subprocess.run(
        ["find", str(WILD_DIR), "-maxdepth", "1", "-name", "*.sol",
         "-size", f"-{SIZE_LIMIT_BYTES}c"],
        capture_output=True, text=True, timeout=120,
    )
    import random
    all_file_list = [p.strip() for p in find_r.stdout.splitlines() if p.strip()]
    # Exclude already-labeled files from the pool
    all_file_list = [p for p in all_file_list if p not in already_labeled]
    random.seed(42)
    random.shuffle(all_file_list)
    sample_pool = all_file_list[:POOL_SIZE]
    print(f"    {len(sample_pool)} unlabeled small files in pool (pool_size={POOL_SIZE})")

    # Arithmetic: grep for unsafe raw arithmetic patterns (old-style, no SafeMath)
    # Use multiple indicators to catch more arithmetic candidates
    print("  Finding arithmetic candidates ...", flush=True)
    arith_a = grep_on_pool("= balances[", sample_pool, max_results=600)
    arith_b = grep_on_pool("msg.value +", sample_pool, max_results=400)
    arith_paths = list(dict.fromkeys(arith_a + arith_b))  # dedup, preserve order
    # Also include overflow keyword as before
    arith_c = grep_on_pool("overflow", sample_pool, max_results=600)
    arith_paths = list(dict.fromkeys(arith_paths + arith_c))[:800]
    print(f"    {len(arith_paths)} arithmetic candidates")

    print("  Finding time_manipulation candidates (block.timestamp) ...", flush=True)
    time_paths = grep_on_pool("block.timestamp", sample_pool, max_results=800)
    print(f"    {len(time_paths)} candidates")

    print("  Finding reentrancy candidates (.call.value) ...", flush=True)
    reent_paths = grep_on_pool(".call.value(", sample_pool, max_results=600)
    print(f"    {len(reent_paths)} candidates")

    # Clean candidates: files NOT in any keyword list
    keyword_set = set(time_paths + reent_paths + arith_paths)
    clean_paths = [p for p in sample_pool if p not in keyword_set][:600]
    print(f"  Clean candidates: {len(clean_paths)}")

    # Build priority queue: rarest class first (arithmetic prioritized)
    seen: set[str] = set()
    queue: list[tuple[str, str]] = []
    for paths in [arith_paths, time_paths, reent_paths, clean_paths]:
        for p in paths:
            if p in seen:
                continue
            seen.add(p)
            queue.append((p, assign_solc(p)))

    # Limit queue to what we actually need
    queue = queue[:max(need * 2, 3000)]  # keep buffer to account for failures
    print(f"\nTotal queue: {len(queue)} new contracts to analyze")

    counts = Counter({k: 0 for k in range(4)})
    counts.update(labels.values())
    print(f"Existing label distribution: {dict(sorted(counts.items()))}")

    # --- Phase 3: Slither analysis ---
    t0 = time.time()
    done = 0
    saved_at = len(labels)

    print(f"\nAnalyzing (target: {MAX_FILES} total labels) ...", flush=True)
    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(analyze, item): item for item in queue}
        for fut in as_completed(futures):
            path_str, label = fut.result()
            done += 1

            if label is not None:
                labels[path_str] = label
                counts[label] += 1

            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            print(
                f"\r[{done}/{len(queue)}] total_labels={len(labels)} "
                f"dist={dict(sorted(counts.items()))} "
                f"rate={rate:.1f}/s",
                end="", flush=True,
            )

            if len(labels) - saved_at >= 100:
                with open(OUT_FILE, "w") as f:
                    json.dump(labels, f)
                saved_at = len(labels)

            # Stop when we have enough total labels
            if len(labels) >= MAX_FILES:
                print(f"\nReached MAX_FILES={MAX_FILES} total labels. Stopping.")
                pool.shutdown(wait=False, cancel_futures=True)
                break

    print()
    with open(OUT_FILE, "w") as f:
        json.dump(labels, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n=== Wild Labeling Summary ===")
    print(f"Attempted (this run): {done}")
    print(f"Total labeled:        {len(labels)}")
    print(f"Compile/parse failures: {done - (len(labels) - len(already_labeled))}")
    print(f"Elapsed:              {elapsed:.0f}s")
    for lbl, name in [(0, "clean"), (1, "reentrancy"), (2, "arithmetic"), (3, "time_manipulation")]:
        print(f"  label {lbl} ({name:20s}): {counts[lbl]}")
    print(f"Saved → {OUT_FILE}")


if __name__ == "__main__":
    main()
