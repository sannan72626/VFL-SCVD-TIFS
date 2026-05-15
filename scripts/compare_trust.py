"""Read final_metrics.json from trust-experiment runs D1–D5 and emit a
Markdown comparison table to outputs/trust_comparison.md and stdout.

Usage:
    python scripts/compare_trust.py
"""

from __future__ import annotations

import json
import os

EXPERIMENTS = [
    ("trust_D1", "FedAvg",   "sign_flip",  "20%"),
    ("trust_D2", "FLTrust",  "sign_flip",  "20%"),
    ("trust_D3", "Krum",     "sign_flip",  "20%"),
    ("trust_D4", "FLTrust",  "sign_flip",  "30%"),
    ("trust_D5", "FLTrust",  "backdoor",   "20%"),
]

COLUMNS = [
    ("Exp",             lambda r: r["label"]),
    ("Aggregator",      lambda r: r["aggregator"]),
    ("Attack",          lambda r: r["attack"]),
    ("Malicious",       lambda r: r["malicious"]),
    ("Accuracy",        lambda r: f"{r['accuracy']:.4f}"),
    ("F1 (macro)",      lambda r: f"{r['f1_macro']:.4f}"),
    ("MCC",             lambda r: f"{r['mcc']:.4f}"),
    ("Rounds OK",       lambda r: str(r["rounds_finalized"])),
    ("Rounds Rej",      lambda r: str(r["rounds_rejected"])),
]


def load_row(exp_name: str, aggregator: str, attack: str, malicious: str) -> dict | None:
    path = os.path.join("outputs", exp_name, "results", "final_metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    fm = data.get("final_metrics", {})
    return {
        "label": exp_name,
        "aggregator": aggregator,
        "attack": attack,
        "malicious": malicious,
        "accuracy": fm.get("accuracy", float("nan")),
        "f1_macro": fm.get("f1_macro", float("nan")),
        "mcc": fm.get("mcc", float("nan")),
        "rounds_finalized": data.get("rounds_finalized", 0),
        "rounds_rejected": data.get("rounds_rejected", 0),
    }


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _md_sep(widths: list[int]) -> str:
    return "| " + " | ".join("-" * w for w in widths) + " |"


def build_table(rows: list[dict]) -> str:
    headers = [c[0] for c in COLUMNS]
    data_cells = [[fn(r) for _, fn in COLUMNS] for r in rows]
    widths = [max(len(h), max((len(d[i]) for d in data_cells), default=0))
              for i, h in enumerate(headers)]
    lines = [
        _md_row([h.ljust(widths[i]) for i, h in enumerate(headers)]),
        _md_sep(widths),
    ]
    for cells in data_cells:
        lines.append(_md_row([cells[i].ljust(widths[i]) for i in range(len(cells))]))
    return "\n".join(lines)


def main() -> None:
    rows = []
    missing = []
    for exp_name, aggregator, attack, malicious in EXPERIMENTS:
        row = load_row(exp_name, aggregator, attack, malicious)
        if row is None:
            missing.append(exp_name)
            print(f"[WARN] No results found for {exp_name} — skipping.")
        else:
            rows.append(row)

    if not rows:
        print("No experiment results found. Run D1–D5 first.")
        return

    table = build_table(rows)
    print("\n## Trust-Aware Aggregation Comparison\n")
    print(table)

    out_path = os.path.join("outputs", "trust_comparison.md")
    os.makedirs("outputs", exist_ok=True)
    with open(out_path, "w") as f:
        f.write("## Trust-Aware Aggregation Comparison\n\n")
        f.write(table)
        f.write("\n")
        if missing:
            f.write(f"\n_Missing experiments: {', '.join(missing)}_\n")

    print(f"\nTable written to {out_path}")


if __name__ == "__main__":
    main()
