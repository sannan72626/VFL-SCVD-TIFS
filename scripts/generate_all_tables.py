"""Generate master results tables from all experiment outputs.

Reads experiment final_metrics.json files and writes outputs/all_results.md
with 8 tables covering all aspects of the journal paper evaluation.

Usage:
    python scripts/generate_all_tables.py [--outputs-dir /path/to/outputs]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
DEFAULT_OUTPUTS = ROOT / "outputs"


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _m(d: dict, key: str, fmt: str = ".4f") -> str:
    fm = d.get("final_metrics", d)
    v = fm.get(key)
    if v is None:
        return "N/A"
    return format(float(v), fmt)


def _avg_chain_ms(exp_dir: Path) -> str:
    csv_path = exp_dir / "results" / "round_metrics.csv"
    if not csv_path.exists():
        return "N/A"
    try:
        vals = []
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                v = row.get("chain_commit_sec", "")
                if v:
                    vals.append(float(v) * 1000)
        return f"{sum(vals)/len(vals):.0f}" if vals else "N/A"
    except Exception:
        return "N/A"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(h), max((len(str(r[i])) for r in rows), default=0))
              for i, h in enumerate(headers)]
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    header = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    lines = [header, sep]
    for row in rows:
        lines.append("| " + " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(row)) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outputs-dir", default=str(DEFAULT_OUTPUTS))
    args = p.parse_args()
    out_dir = Path(args.outputs_dir)

    sections: list[str] = []
    sections.append("# VFL-SCVD-TIFS — Master Results Tables\n")
    sections.append(f"Generated from `{out_dir}`\n")

    # -----------------------------------------------------------------------
    # Table I — Centralized baselines
    # -----------------------------------------------------------------------
    cent = _load(out_dir / "paper1" / "centralized_gat.json")
    sections.append("## Table I — Centralized Baseline (EvidenceAwareGAT, SmartBugs)\n")
    rows_cent = []
    if cent:
        rows_cent.append([
            "GAT (centralized)",
            f"{cent.get('train_size','?')} / {cent.get('test_size','?')}",
            f"{cent.get('final_accuracy', 0):.4f}",
            f"{cent.get('final_f1_macro', 0):.4f}",
            f"{cent.get('final_mcc', 0):.4f}",
            f"{cent.get('best_epoch','?')}/50",
            f"{cent.get('training_time_s', 0)/60:.1f} min",
        ])
    sections.append(md_table(
        ["Model", "Train/Test", "Acc", "F1-macro", "MCC", "Best epoch", "Time"],
        rows_cent or [["N/A"] * 7],
    ))
    sections.append("")

    # -----------------------------------------------------------------------
    # Table II — FL accuracy across models and splits
    # -----------------------------------------------------------------------
    sections.append("## Table II — FL Accuracy: Model x Data-split (PureChain, 15 rounds)\n")
    fl_rows = []
    fl_experiments = [
        ("GAT", "IID",     "pc_gat_baseline"),
        ("GAT", "Non-IID", "pc_B3_gat_noniid"),
        ("Seq256", "IID",  "pc_seq256_baseline"),
        ("Seq256", "Non-IID", "pc_seq256_non_iid"),
        ("Weighted", "IID",    "pc_weighted_baseline"),
        ("Weighted", "Non-IID","pc_weighted_non_iid"),
    ]
    for model, split, exp in fl_experiments:
        d = _load(out_dir / exp / "results" / "final_metrics.json")
        if d:
            fl_rows.append([model, split,
                            _m(d, "accuracy"), _m(d, "f1_macro"), _m(d, "mcc"),
                            f"{d.get('rounds_finalized', d.get('rounds','?'))}/{d.get('rounds', 15)}"])
        else:
            fl_rows.append([model, split, "N/A", "N/A", "N/A", "N/A"])
    sections.append(md_table(
        ["Model", "Split", "Acc", "F1-macro", "MCC", "Rounds ok"],
        fl_rows,
    ))
    sections.append("")

    # -----------------------------------------------------------------------
    # Table III — Verifiability (dishonest aggregator)
    # -----------------------------------------------------------------------
    sections.append("## Table III — Verifiability: Dishonest Aggregator Detection\n")
    ver_rows = []
    ver_experiments = [
        ("GAT",     "pc_gat_baseline",      "pc_gat_baseline"),
        ("GAT",     "purechain_dishonest",   "purechain_dishonest"),
        ("Seq256",  "pc_seq256_baseline",    "pc_seq256_baseline"),
        ("Seq256",  "pc_seq256_dishonest",   "pc_seq256_dishonest"),
        ("Weighted","pc_weighted_baseline",  "pc_weighted_baseline"),
        ("Weighted","pc_weighted_dishonest", "pc_weighted_dishonest"),
    ]
    for model, exp, _ in ver_experiments:
        d = _load(out_dir / exp / "results" / "final_metrics.json")
        if d:
            rej = d.get("rounds_rejected", 0)
            total = d.get("rounds", 15)
            honest = "Honest" if rej == 0 else "Dishonest"
            ver_rows.append([model, honest,
                             _m(d, "accuracy"), _m(d, "f1_macro"),
                             f"{rej}/{total}"])
        else:
            ver_rows.append([model, "N/A", "N/A", "N/A", "N/A"])
    sections.append(md_table(
        ["Model", "Aggregator", "Acc", "F1-macro", "Rounds rejected"],
        ver_rows,
    ))
    sections.append("")

    # -----------------------------------------------------------------------
    # Table IV — Trust-aware aggregation (D1..D5)
    # -----------------------------------------------------------------------
    sections.append("## Table IV — Trust-Aware FedAvg (GAT, IID, 15 rounds)\n")
    trust_desc = {
        "trust_D1": "baseline FedAvg",
        "trust_D2": "1 malicious (sign-flip)",
        "trust_D3": "2 malicious (sign-flip)",
        "trust_D4": "trust-weighted agg",
        "trust_D5": "trust + exclusion",
    }
    trust_rows = []
    for exp, desc in trust_desc.items():
        d = _load(out_dir / exp / "results" / "final_metrics.json")
        if d:
            trust_rows.append([exp, desc,
                               _m(d, "accuracy"), _m(d, "f1_macro"), _m(d, "mcc"),
                               f"{d.get('rounds_finalized', d.get('rounds','?'))}/{d.get('rounds',15)}"])
        else:
            trust_rows.append([exp, desc, "N/A", "N/A", "N/A", "N/A"])
    sections.append(md_table(
        ["Exp", "Setting", "Acc", "F1-macro", "MCC", "Rounds ok"],
        trust_rows,
    ))
    sections.append("")

    # -----------------------------------------------------------------------
    # Table V — DP noise vs accuracy tradeoff
    # -----------------------------------------------------------------------
    sections.append("## Table V — Differential Privacy: Noise vs Accuracy\n")
    dp_sigma_map = {
        "dp_sigma_001": (0.01, 5_397_282),
        "dp_sigma_01":  (0.1,  51_282),
        "dp_sigma_05":  (0.5,  169),
        "dp_sigma_10":  (1.0,  16),
    }
    dp_rows = []
    for exp, (sigma, eps) in dp_sigma_map.items():
        d = _load(out_dir / exp / "results" / "final_metrics.json")
        acc = _m(d, "accuracy") if d else "N/A"
        f1  = _m(d, "f1_macro") if d else "N/A"
        dp_rows.append([f"{sigma}", f"{eps:,}", acc, f1])

    # Also add B4 (PureChain GAT+DP)
    d_b4 = _load(out_dir / "pc_B4_gat_dp" / "results" / "final_metrics.json")
    if d_b4:
        dp_rows.append(["0.01 (pc_B4)", "5,397,282", _m(d_b4, "accuracy"), _m(d_b4, "f1_macro")])
    sections.append(md_table(
        ["sigma", "epsilon (approx)", "Acc", "F1-macro"],
        dp_rows,
    ))
    sections.append("")

    # -----------------------------------------------------------------------
    # Table VI — Vulnerability lifecycle (E1)
    # -----------------------------------------------------------------------
    sections.append("## Table VI — Vulnerability Lifecycle (E1_lifecycle, GAT, 15 rounds)\n")
    lc = _load(out_dir / "E1_lifecycle" / "results" / "final_metrics.json")
    lc_vuln = _load(out_dir / "E1_lifecycle" / "results" / "vuln_lifecycle.json")
    lc_rows = []
    if lc:
        lc_rows.append(["FL accuracy", _m(lc, "accuracy")])
        lc_rows.append(["F1-macro",    _m(lc, "f1_macro")])
        lc_rows.append(["MCC",         _m(lc, "mcc")])
        lc_rows.append(["Lifecycle entries (total)", str(lc.get("lifecycle_total_entries", "N/A"))])
        summary = lc.get("lifecycle_summary", {})
        for state, count in sorted(summary.items()):
            lc_rows.append([f"  -> {state}", str(count)])
    if lc_vuln:
        n_closed = sum(1 for v in lc_vuln.values() if v.get("state") == "CLOSED")
        n_patched = sum(1 for v in lc_vuln.values() if v.get("state") == "PATCHED")
        lc_rows.append(["CLOSED (in file)", str(n_closed)])
        lc_rows.append(["PATCHED (in file)", str(n_patched)])
    sections.append(md_table(["Metric", "Value"], lc_rows or [["N/A", "N/A"]]))
    sections.append("")

    # -----------------------------------------------------------------------
    # Table VII — On-chain overhead (commit latency per round)
    # -----------------------------------------------------------------------
    sections.append("## Table VII — On-Chain Commit Latency (PureChain testnet, mean per round)\n")
    overhead_exps = [
        ("pc_gat_baseline",   "GAT IID"),
        ("pc_B3_gat_noniid",  "GAT Non-IID"),
        ("pc_B4_gat_dp",      "GAT + DP"),
        ("pc_B5_gat_secagg",  "GAT + SecAgg"),
        ("pc_C2_gat_dishonest","GAT + dishonest agg"),
        ("pc_C3_gat_dishonest_evidence", "GAT + dishonest evidence"),
        ("pc_seq256_baseline","Seq256 IID"),
        ("pc_weighted_baseline","Weighted IID"),
    ]
    oh_rows = []
    for exp, label in overhead_exps:
        ms = _avg_chain_ms(out_dir / exp)
        d = _load(out_dir / exp / "results" / "final_metrics.json")
        rej = f"{d.get('rounds_rejected',0)}/{d.get('rounds',15)}" if d else "N/A"
        oh_rows.append([label, ms, rej])
    sections.append(md_table(
        ["Experiment", "Avg chain ms/round", "Rounds rejected"],
        oh_rows,
    ))
    sections.append("")

    # -----------------------------------------------------------------------
    # Table VIII — Cross-dataset generalization (E2)
    # -----------------------------------------------------------------------
    sections.append("## Table VIII — Cross-Dataset Generalization (E2)\n")
    e2 = _load(out_dir / "E2_cross_dataset" / "cross_dataset.json")
    e2_rows = []
    if e2:
        for key, v in e2.items():
            e2_rows.append([
                key,
                v.get("train_dataset", "?"),
                v.get("test_dataset", "?"),
                str(v.get("train_size", "?")),
                str(v.get("test_size", "?")),
                f"{v.get('accuracy', 0):.4f}",
                f"{v.get('f1_macro', 0):.4f}",
                f"{v.get('mcc', 0):.4f}",
                f"{v.get('training_time_s', 0):.0f}s",
            ])
    sections.append(md_table(
        ["Direction", "Train", "Test", "|Train|", "|Test|", "Acc", "F1-macro", "MCC", "Time"],
        e2_rows or [["N/A"] * 9],
    ))
    sections.append("")

    # -----------------------------------------------------------------------
    # Write output
    # -----------------------------------------------------------------------
    out_path = out_dir / "all_results.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(sections))
    print(f"Wrote {out_path}")

    # Also print a compact summary to stdout
    print("\n=== Quick Summary ===")
    cent_acc = cent.get("final_accuracy", 0) if cent else 0
    print(f"Centralized GAT:   acc={cent_acc:.4f}")
    d = _load(out_dir / "pc_gat_baseline" / "results" / "final_metrics.json")
    if d:
        print(f"FL GAT IID:        acc={_m(d,'accuracy')}  f1={_m(d,'f1_macro')}")
    d = _load(out_dir / "pc_B3_gat_noniid" / "results" / "final_metrics.json")
    if d:
        print(f"FL GAT Non-IID:    acc={_m(d,'accuracy')}  f1={_m(d,'f1_macro')}")
    if e2:
        for key, v in e2.items():
            print(f"E2 {key}: acc={v.get('accuracy',0):.4f}  f1={v.get('f1_macro',0):.4f}")


if __name__ == "__main__":
    main()
