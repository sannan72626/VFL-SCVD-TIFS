"""Read final_metrics.json from each experiment under outputs/ and produce a
comparison table in three formats: terminal, CSV, and Markdown.

Usage:
    python scripts/compare_experiments.py
"""

from __future__ import annotations

import csv
import json
import os


EXPERIMENTS = ["baseline", "dp_fedavg", "dishonest_aggregator", "baseline_non_iid"]

COLUMNS = [
    "experiment",
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "mcc",
    "rounds_finalized",
    "rounds_rejected",
]


def load_row(exp: str) -> dict | None:
    path = os.path.join("outputs", exp, "results", "final_metrics.json")
    if not os.path.exists(path):
        print(f"  [WARN] missing: {path}")
        return None
    with open(path) as f:
        data = json.load(f)
    fm = data.get("final_metrics", {})
    return {
        "experiment": exp,
        "accuracy": fm.get("accuracy", float("nan")),
        "precision_macro": fm.get("precision_macro", float("nan")),
        "recall_macro": fm.get("recall_macro", float("nan")),
        "f1_macro": fm.get("f1_macro", float("nan")),
        "mcc": fm.get("mcc", float("nan")),
        "rounds_finalized": data.get("rounds_finalized", "?"),
        "rounds_rejected": data.get("rounds_rejected", "?"),
    }


def fmt(v: object) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def print_table(rows: list[dict]) -> None:
    widths = {col: max(len(col), max(len(fmt(r[col])) for r in rows)) for col in COLUMNS}
    sep = "  ".join("-" * widths[c] for c in COLUMNS)
    header = "  ".join(c.ljust(widths[c]) for c in COLUMNS)
    print()
    print(header)
    print(sep)
    for r in rows:
        print("  ".join(fmt(r[c]).ljust(widths[c]) for c in COLUMNS))
    print()


def write_csv(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"CSV written: {path}")


def write_markdown(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("| " + " | ".join(COLUMNS) + " |\n")
        f.write("| " + " | ".join("---" for _ in COLUMNS) + " |\n")
        for r in rows:
            f.write("| " + " | ".join(fmt(r[c]) for c in COLUMNS) + " |\n")
    print(f"Markdown written: {path}")


def main() -> None:
    rows = []
    for exp in EXPERIMENTS:
        row = load_row(exp)
        if row is not None:
            rows.append(row)

    if not rows:
        print("No experiment results found. Run the experiments first.")
        return

    print_table(rows)
    write_csv(rows, os.path.join("outputs", "comparison.csv"))
    write_markdown(rows, os.path.join("outputs", "comparison.md"))


if __name__ == "__main__":
    main()
