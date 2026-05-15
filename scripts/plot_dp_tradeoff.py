"""Privacy-utility tradeoff curve from the σ sweep + DP epsilon accounting."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("outputs/figures", exist_ok=True)

SIGMA_LABELS = {
    "dp_sigma_001": 0.01,
    "dp_sigma_01": 0.1,
    "dp_sigma_05": 0.5,
    "dp_sigma_10": 1.0,
}
NO_DP_ACC = 0.7490  # weighted_baseline (no DP)

# Load per-sigma model metrics
sigmas, accs, f1s = [], [], []
for exp, sigma in sorted(SIGMA_LABELS.items(), key=lambda x: x[1]):
    path = f"outputs/{exp}/results/final_metrics.json"
    with open(path) as f:
        d = json.load(f)
    m = d["final_metrics"]
    sigmas.append(sigma)
    accs.append(m["accuracy"])
    f1s.append(m["f1_macro"])
    print(f"  sigma={sigma}: acc={m['accuracy']:.4f}  f1={m['f1_macro']:.4f}")

# Load epsilon values
with open("outputs/dp_epsilon.json") as f:
    eps_data = json.load(f)
epsilons = [eps_data[str(s)]["epsilon"] for s in sigmas]
method = eps_data[str(sigmas[0])].get("method", "?")
print(f"\nEpsilon accounting method: {method}")
for s, e in zip(sigmas, epsilons):
    print(f"  sigma={s}: ε={e:.4f}")

# Plot
fig, ax1 = plt.subplots(figsize=(8, 5))
ax2 = ax1.twinx()

x = np.array(sigmas)

l1, = ax1.plot(x, accs,  color="steelblue",  marker="o",  linewidth=2,
               markersize=8, label="Accuracy")
l2, = ax1.plot(x, f1s,   color="darkorange",  marker="s",  linewidth=2,
               markersize=8, label="F1 macro")
l3, = ax2.plot(x, epsilons, color="crimson", marker="^", linewidth=2,
               markersize=8, linestyle="--", label="Privacy budget ε")

ax1.axhline(y=NO_DP_ACC, color="gray", linestyle="--", linewidth=1.2,
            label=f"No-DP baseline ({NO_DP_ACC:.4f})")

ax1.set_xscale("log")
ax1.set_xlabel("Noise σ (log scale)", fontsize=12)
ax1.set_ylabel("Classification performance", fontsize=12)
ax2.set_ylabel("Privacy budget ε (↓ more private)", fontsize=12, color="crimson")
ax2.tick_params(axis="y", labelcolor="crimson")

ax1.set_xticks(sigmas)
ax1.set_xticklabels([str(s) for s in sigmas])

ax1.set_ylim(0.0, 1.0)

lines = [l1, l2, l3,
         plt.Line2D([0], [0], color="gray", linestyle="--",
                    label=f"No-DP baseline ({NO_DP_ACC:.4f})")]
ax1.legend(handles=lines, loc="upper right", fontsize=10)

ax1.grid(True, which="both", alpha=0.3)
ax1.set_title("Privacy-Utility Tradeoff (DP-FedAvg)", fontsize=13, fontweight="bold")

fig.tight_layout()
out = "outputs/figures/dp_tradeoff.png"
fig.savefig(out, dpi=150)
print(f"\nSaved → {out}")
