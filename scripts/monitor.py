"""Real-time round monitor for the FL-SCVD simulation.

Tails round_metrics.csv and prints a one-line summary for each new row as it
is appended. Replaces `tail -f` on Windows where that command is unavailable.

Usage:
    python scripts/monitor.py --results-dir outputs/baseline/results

    # Or point at any experiment:
    python scripts/monitor.py --results-dir outputs/dp_fedavg/results

Press Ctrl+C to stop.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time


# Columns written by fl_loop.py in this order:
#   round, accuracy, precision_macro, recall_macro, f1_macro, mcc,
#   eval_loss, global_hash_actual, global_hash_posted, finalized,
#   num_ok, num_reject, round_wallclock_sec, chain_commit_sec

_POLL_INTERVAL = 0.5  # seconds between file checks


def _fmt_row(row: dict[str, str]) -> str:
    round_num = row.get("round", "?")
    acc = float(row.get("accuracy", 0))
    f1 = float(row.get("f1_macro", 0))
    finalized = row.get("finalized", "?")
    num_ok = row.get("num_ok", "?")
    num_reject = row.get("num_reject", "?")
    wall = float(row.get("round_wallclock_sec", 0))

    finalized_tag = "FINAL" if finalized.lower() == "true" else "REJCT"
    verdict_str = f"ok={num_ok} rej={num_reject}"

    return (
        f"  round {round_num:>3s}  "
        f"acc={acc:.4f}  f1={f1:.4f}  "
        f"[{finalized_tag}]  {verdict_str}  "
        f"wall={wall:.1f}s"
    )


def tail_csv(csv_path: str) -> None:
    print(f"Monitoring: {csv_path}")
    print("  Waiting for the simulation to write its first round …")
    print("  (Press Ctrl+C to stop)\n")

    seen_rows = 0
    header: list[str] | None = None

    while True:
        try:
            if not os.path.exists(csv_path):
                time.sleep(_POLL_INTERVAL)
                continue

            with open(csv_path, newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                if header is None and reader.fieldnames:
                    header = reader.fieldnames

            new_rows = rows[seen_rows:]
            for row in new_rows:
                print(_fmt_row(row), flush=True)
            seen_rows += len(new_rows)

            time.sleep(_POLL_INTERVAL)

        except KeyboardInterrupt:
            print("\nMonitor stopped.")
            sys.exit(0)
        except Exception as exc:
            # Don't crash on transient read errors during atomic writes.
            print(f"  [warn] {exc}", file=sys.stderr)
            time.sleep(_POLL_INTERVAL)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time FL round monitor (Windows-friendly tail)")
    p.add_argument(
        "--results-dir",
        default="outputs/results",
        help="Directory containing round_metrics.csv (default: outputs/results)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    csv_path = os.path.join(args.results_dir, "round_metrics.csv")
    tail_csv(csv_path)
