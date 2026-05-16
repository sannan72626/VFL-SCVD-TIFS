"""Generate all 5 paper figures.

Figures produced:
  Fig 1: System architecture diagram (text-based / matplotlib block diagram)
  Fig 2: FL convergence curves (accuracy vs round) across models
  Fig 3: Trust-aware aggregation comparison (bar chart)
  Fig 4: DP noise vs accuracy tradeoff (line + scatter)
  Fig 5: Vulnerability lifecycle state distribution (stacked bar)

Usage:
    python scripts/generate_all_figures.py [--outputs-dir /path/to/outputs]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("WARNING: matplotlib not found — figures will not be generated", file=sys.stderr)

DEFAULT_OUTPUTS = ROOT / "outputs"
FIGURES_DIR = DEFAULT_OUTPUTS / "figures"


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _load_round_csv(exp_dir: Path) -> list[dict]:
    csv_path = exp_dir / "results" / "round_metrics.csv"
    if not csv_path.exists():
        return []
    rows = []
    try:
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                rows.append(row)
    except Exception:
        pass
    return rows


# ---------------------------------------------------------------------------
# Figure 1: System architecture block diagram
# ---------------------------------------------------------------------------

def fig1_architecture(fig_dir: Path) -> None:
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    def box(x, y, w, h, label, color, fontsize=9):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                                        facecolor=color, edgecolor="black", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="gray", lw=1.5))

    # Smart contracts (data source)
    box(0.2, 5.2, 2.2, 1.2, "Smart Contract\nSource Files\n(SmartBugs / SolidiFI)", "#AED6F1", 8)

    # AST parser
    box(3.0, 5.2, 2.0, 1.2, "AST Parser\n(solc + solcx)\nGraph Builder", "#A9DFBF", 8)
    arrow(2.4, 5.8, 3.0, 5.8)

    # Client nodes
    for i, cx in enumerate([0.3, 1.5, 3.0, 4.5, 5.7]):
        box(cx, 3.0, 1.0, 1.0, f"Client\n{i+1}", "#F9E79F", 7)
        arrow(4.0, 5.2, cx + 0.5, 4.0)

    # EvidenceAwareGAT
    box(2.5, 3.0, 2.0, 1.0, "Evidence-Aware\nGAT Model", "#F0B27A", 8)

    # Aggregator
    box(2.5, 1.5, 2.0, 1.0, "Verifiable\nFedAvg Aggregator", "#D7BDE2", 8)
    arrow(3.5, 3.0, 3.5, 2.5)

    # PureChain / Blockchain
    box(6.5, 1.5, 3.0, 1.0, "PureChain Testnet\nUpdateRegistry | ModelRegistry\nVerificationLog", "#FAD7A0", 7)
    arrow(4.5, 2.0, 6.5, 2.0)

    # Validators
    for i, vx in enumerate([7.0, 8.0, 9.0, 10.0]):
        box(vx, 3.2, 0.8, 0.8, f"V{i+1}", "#D5D8DC", 7)
        arrow(vx + 0.4, 3.2, vx + 0.4, 2.5)

    # Lifecycle
    box(6.5, 5.2, 3.0, 1.2, "VulnLifecycle.sol\nREPORTED -> VERIFIED\n-> PATCHED -> CLOSED", "#FADBD8", 7)
    arrow(8.0, 2.5, 8.0, 5.2)

    ax.set_title("VFL-SCVD System Architecture", fontsize=13, fontweight="bold", pad=10)
    out = fig_dir / "fig1_architecture.pdf"
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.savefig(str(out).replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 2: FL convergence curves
# ---------------------------------------------------------------------------

def fig2_convergence(out_dir: Path, fig_dir: Path) -> None:
    if not HAS_MPL:
        return

    experiments = {
        "GAT IID":         out_dir / "pc_gat_baseline",
        "GAT Non-IID":     out_dir / "pc_B3_gat_noniid",
        "Seq256 IID":      out_dir / "pc_seq256_baseline",
        "Weighted IID":    out_dir / "pc_weighted_baseline",
    }
    colors = ["#2980B9", "#E74C3C", "#27AE60", "#8E44AD"]
    styles = ["-", "--", "-.", ":"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for (label, exp_dir), color, ls in zip(experiments.items(), colors, styles):
        rows = _load_round_csv(exp_dir)
        if not rows:
            continue
        rounds = [int(r["round"]) for r in rows]
        acc = [float(r["accuracy"]) for r in rows]
        f1  = [float(r["f1_macro"]) for r in rows]
        axes[0].plot(rounds, acc, label=label, color=color, ls=ls, lw=1.8, marker="o", ms=4)
        axes[1].plot(rounds, f1,  label=label, color=color, ls=ls, lw=1.8, marker="o", ms=4)

    for ax, title, ylabel in zip(axes, ["Accuracy", "F1-Macro"], ["Accuracy", "F1-Macro"]):
        ax.set_xlabel("FL Round", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.0)

    fig.suptitle("FL Convergence on PureChain (SmartBugs)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = fig_dir / "fig2_convergence.pdf"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.savefig(str(out).replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 3: Trust-aware aggregation comparison
# ---------------------------------------------------------------------------

def fig3_trust(out_dir: Path, fig_dir: Path) -> None:
    if not HAS_MPL:
        return

    trust_exps = [
        ("D1: FedAvg",   "trust_D1"),
        ("D2: 1 mal.",   "trust_D2"),
        ("D3: 2 mal.",   "trust_D3"),
        ("D4: TW-Agg",   "trust_D4"),
        ("D5: TW+Excl",  "trust_D5"),
    ]
    labels, accs, f1s, mccs = [], [], [], []
    for label, exp in trust_exps:
        d = _load(out_dir / exp / "results" / "final_metrics.json")
        if d:
            m = d.get("final_metrics", {})
            labels.append(label)
            accs.append(m.get("accuracy", 0))
            f1s.append(m.get("f1_macro", 0))
            mccs.append(m.get("mcc", 0))

    if not labels:
        print("No trust experiment data found")
        return

    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, accs, width, label="Accuracy", color="#2980B9", alpha=0.85)
    ax.bar(x,         f1s,  width, label="F1-Macro",  color="#27AE60", alpha=0.85)
    ax.bar(x + width, mccs, width, label="MCC",        color="#E74C3C", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.set_title("Trust-Aware Aggregation (GAT, IID, 15 rounds)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    out = fig_dir / "fig3_trust_comparison.pdf"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.savefig(str(out).replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 4: DP noise tradeoff
# ---------------------------------------------------------------------------

def fig4_dp_tradeoff(out_dir: Path, fig_dir: Path) -> None:
    if not HAS_MPL:
        return

    sigma_exp = [
        (0.01, "dp_sigma_001"),
        (0.10, "dp_sigma_01"),
        (0.50, "dp_sigma_05"),
        (1.00, "dp_sigma_10"),
    ]
    sigmas, accs, f1s = [], [], []
    for sigma, exp in sigma_exp:
        d = _load(out_dir / exp / "results" / "final_metrics.json")
        if d:
            m = d.get("final_metrics", {})
            sigmas.append(sigma)
            accs.append(m.get("accuracy", 0))
            f1s.append(m.get("f1_macro", 0))

    if not sigmas:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sigmas, accs, "o-", label="Accuracy", color="#2980B9", lw=2, ms=7)
    ax.plot(sigmas, f1s,  "s--", label="F1-Macro",  color="#E74C3C", lw=2, ms=7)
    ax.set_xscale("log")
    ax.set_xlabel("DP Noise Sigma (log scale)", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.set_title("Differential Privacy: Noise vs Utility Tradeoff", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = fig_dir / "fig4_dp_tradeoff.pdf"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.savefig(str(out).replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 5: Vulnerability lifecycle distribution
# ---------------------------------------------------------------------------

def fig5_lifecycle(out_dir: Path, fig_dir: Path) -> None:
    if not HAS_MPL:
        return

    lc_path = out_dir / "E1_lifecycle" / "results" / "vuln_lifecycle.json"
    if not lc_path.exists():
        print(f"No lifecycle file at {lc_path}")
        return

    with open(lc_path) as f:
        lc = json.load(f)

    # Group by round, count states per round
    round_states: dict[int, dict[str, int]] = {}
    for entry in lc.values():
        r = entry.get("round", 0)
        state = entry.get("state", "UNKNOWN")
        if r not in round_states:
            round_states[r] = {}
        round_states[r][state] = round_states[r].get(state, 0) + 1

    rounds = sorted(round_states.keys())
    states_order = ["REPORTED", "VERIFIED", "PATCHED", "CLOSED"]
    colors_map = {"REPORTED": "#F9E79F", "VERIFIED": "#A9DFBF",
                  "PATCHED":  "#AED6F1", "CLOSED":   "#D7BDE2"}

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bottom = np.zeros(len(rounds))
    for state in states_order:
        counts = np.array([round_states[r].get(state, 0) for r in rounds])
        ax.bar(rounds, counts, bottom=bottom, label=state,
               color=colors_map.get(state, "gray"), alpha=0.85, edgecolor="white")
        bottom += counts

    ax.set_xlabel("FL Round", fontsize=11)
    ax.set_ylabel("Vulnerability Entries", fontsize=11)
    ax.set_title("Vulnerability Lifecycle State Distribution per Round", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_xticks(rounds)
    plt.tight_layout()
    out = fig_dir / "fig5_lifecycle.pdf"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.savefig(str(out).replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outputs-dir", default=str(DEFAULT_OUTPUTS))
    args = p.parse_args()
    out_dir = Path(args.outputs_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not HAS_MPL:
        print("matplotlib required. Install: pip install matplotlib numpy")
        sys.exit(1)

    print("Generating Figure 1: Architecture diagram ...")
    fig1_architecture(fig_dir)

    print("Generating Figure 2: Convergence curves ...")
    fig2_convergence(out_dir, fig_dir)

    print("Generating Figure 3: Trust-aware comparison ...")
    fig3_trust(out_dir, fig_dir)

    print("Generating Figure 4: DP tradeoff ...")
    fig4_dp_tradeoff(out_dir, fig_dir)

    print("Generating Figure 5: Lifecycle state distribution ...")
    fig5_lifecycle(out_dir, fig_dir)

    print(f"\nAll figures saved to: {fig_dir}")


if __name__ == "__main__":
    main()
