"""Accuracy convergence curves for IID, DP, and non-IID experiments."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv

os.makedirs("outputs/figures", exist_ok=True)

EXPERIMENTS = [
    ("outputs/pc_weighted_baseline/results/round_metrics.csv", "IID (no DP)",       "steelblue",  "-"),
    ("outputs/pc_weighted_dp/results/round_metrics.csv",       "IID + DP (σ=0.01)", "darkorange", "--"),
    ("outputs/pc_weighted_non_iid/results/round_metrics.csv",  "Non-IID (α=0.1)",   "green",      "-."),
]

fig, ax = plt.subplots(figsize=(8, 5))

for path, label, color, ls in EXPERIMENTS:
    rounds, accs = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            rounds.append(int(row["round"]))
            accs.append(float(row["accuracy"]))
    ax.plot(rounds, accs, color=color, linestyle=ls, linewidth=2,
            marker="o", markersize=5, label=label)

ax.axhline(y=0.5, color="gray", linestyle=":", linewidth=1.2, label="Reference (0.5)")
ax.set_xlabel("Round", fontsize=12)
ax.set_ylabel("Accuracy", fontsize=12)
ax.set_title("Federated Training Convergence", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(1, max(rounds))
ax.set_ylim(0.0, 1.0)

fig.tight_layout()
out = "outputs/figures/convergence_curve.png"
fig.savefig(out, dpi=150)
print(f"Saved → {out}")
