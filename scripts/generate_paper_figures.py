"""
Generate Figure 2 (convergence) and Figure 4 (DP privacy-utility) for the
VFL-SCVD IEEE T-IFS paper from the actual experiment round_metrics.csv files.

Usage:
    python scripts/generate_paper_figures.py
Outputs:
    paper/figures/fig2_convergence.png
    paper/figures/fig4_dp_tradeoff.png
"""
import os
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── paths ──────────────────────────────────────────────────────────────────
ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT    = os.path.join(ROOT, "paper", "figures")
RUNS   = os.path.join(ROOT, "outputs")

# Use consistently warm-started PureChain runs (seed 123 for IID/NonIID;
# seed 42 PureChain for DP which only has warm-started versions)
CSV_IID    = os.path.join(RUNS, "fn_gat_slither_iid_s123",            "results", "round_metrics.csv")
CSV_NONIID = os.path.join(RUNS, "fn_gat_slither_noniid_s123",         "results", "round_metrics.csv")
CSV_DP10   = os.path.join(RUNS, "fn_gat_slither_dpsgd_s10_purechain", "results", "round_metrics.csv")
CSV_DP20   = os.path.join(RUNS, "fn_gat_slither_dpsgd_s20_purechain", "results", "round_metrics.csv")

os.makedirs(OUT, exist_ok=True)

# ── helpers ─────────────────────────────────────────────────────────────────
def load_csv(path, col_acc="accuracy", col_f1="f1_macro"):
    rounds, accs, f1s = [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            rounds.append(int(row["round"]))
            accs.append(float(row[col_acc]) * 100)
            f1s.append(float(row[col_f1]))
    return np.array(rounds), np.array(accs), np.array(f1s)

# IEEE T-IFS style parameters
RC = {
    "font.family":      "serif",
    "font.size":        8,
    "axes.labelsize":   8,
    "axes.titlesize":   8,
    "xtick.labelsize":  7,
    "ytick.labelsize":  7,
    "legend.fontsize":  7,
    "lines.linewidth":  1.4,
    "lines.markersize": 4,
    "axes.linewidth":   0.6,
    "grid.linewidth":   0.4,
    "grid.alpha":       0.4,
    "figure.dpi":       300,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
    "savefig.pad_inches": 0.02,
}
plt.rcParams.update(RC)

COLORS = {
    "iid":    "#1f77b4",   # blue
    "noniid": "#ff7f0e",   # orange
    "dp10":   "#2ca02c",   # green
    "dp20":   "#d62728",   # red
}
MARKS = {"iid": "o", "noniid": "s", "dp10": "^", "dp20": "D"}

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — convergence curves (two panels)
# ═══════════════════════════════════════════════════════════════════════════
r_iid,  a_iid,  f_iid  = load_csv(CSV_IID)
r_nn,   a_nn,   f_nn   = load_csv(CSV_NONIID)
r_dp10, a_dp10, f_dp10 = load_csv(CSV_DP10)
r_dp20, a_dp20, f_dp20 = load_csv(CSV_DP20)

# column width ≈ 3.45 in for IEEE double-column; two panels side-by-side
fig2, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.9, 2.4))

def plot_curve(ax, r, y, key, label):
    ax.plot(r, y, color=COLORS[key], marker=MARKS[key],
            markevery=2, label=label, clip_on=False)

# Panel (a) — Accuracy
for r, a, k, lbl in [
    (r_iid,  a_iid,  "iid",    "IID (no DP)"),
    (r_nn,   a_nn,   "noniid", r"Non-IID $\alpha\!=\!0.5$"),
    (r_dp10, a_dp10, "dp10",   r"DP-SGD $\sigma\!=\!1.0$"),
    (r_dp20, a_dp20, "dp20",   r"DP-SGD $\sigma\!=\!2.0$"),
]:
    plot_curve(ax_a, r, a, k, lbl)

ax_a.set_xlabel("FL Round")
ax_a.set_ylabel("Test Accuracy (%)")
ax_a.set_title("(a) Accuracy vs. Round")
ax_a.set_xlim(1, 15)
ax_a.set_ylim(87, 99)
ax_a.yaxis.set_major_locator(ticker.MultipleLocator(2))
ax_a.xaxis.set_major_locator(ticker.MultipleLocator(2))
ax_a.grid(True, linestyle="--")
ax_a.legend(loc="lower right", framealpha=0.85, edgecolor="0.7")

# Panel (b) — Macro-F1
for r, f, k, lbl in [
    (r_iid,  f_iid,  "iid",    "IID (no DP)"),
    (r_nn,   f_nn,   "noniid", r"Non-IID $\alpha\!=\!0.5$"),
    (r_dp10, f_dp10, "dp10",   r"DP-SGD $\sigma\!=\!1.0$"),
    (r_dp20, f_dp20, "dp20",   r"DP-SGD $\sigma\!=\!2.0$"),
]:
    plot_curve(ax_b, r, f, k, lbl)

ax_b.set_xlabel("FL Round")
ax_b.set_ylabel("Macro-F1")
ax_b.set_title("(b) Macro-F1 vs. Round")
ax_b.set_xlim(1, 15)
ax_b.set_ylim(0.84, 0.99)
ax_b.yaxis.set_major_locator(ticker.MultipleLocator(0.03))
ax_b.xaxis.set_major_locator(ticker.MultipleLocator(2))
ax_b.grid(True, linestyle="--")
ax_b.legend(loc="lower right", framealpha=0.85, edgecolor="0.7")

fig2.tight_layout(pad=0.6, w_pad=1.0)
fig2_path = os.path.join(OUT, "fig2_convergence.png")
fig2.savefig(fig2_path)
plt.close(fig2)
print(f"Saved: {fig2_path}")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 4 — privacy–utility comparison
# ═══════════════════════════════════════════════════════════════════════════
# Data from paper Table V (3-seed means)
labels   = ["No DP\n($\\varepsilon=\\infty$)",
            "DP-SGD $\\sigma=1.0$\n($\\varepsilon=6.60$)",
            "DP-SGD $\\sigma=2.0$\n($\\varepsilon=2.27$)"]
acc_mean = [95.86, 96.68, 96.50]
acc_std  = [0.39,  0.31,  0.33]
f1_mean  = [0.9251, 0.9427, 0.9392]
f1_std   = [0.0068, 0.001,  0.004]
eps_vals = [None, 6.60, 2.27]   # for annotation

x   = np.arange(len(labels))
w   = 0.32
gap = 0.04

fig4, ax_acc = plt.subplots(figsize=(3.45, 2.6))
ax_f1 = ax_acc.twinx()

bars_acc = ax_acc.bar(x - w/2 - gap/2, acc_mean, w,
                       yerr=acc_std, capsize=3,
                       color="#1f77b4", alpha=0.82, label="Accuracy (%)",
                       error_kw={"elinewidth": 0.8, "capthick": 0.8})
bars_f1  = ax_f1.bar(x + w/2 + gap/2, f1_mean,  w,
                      yerr=f1_std,  capsize=3,
                      color="#ff7f0e", alpha=0.82, label="Macro-F1",
                      error_kw={"elinewidth": 0.8, "capthick": 0.8})

# annotate ε values above bars
for i, eps in enumerate(eps_vals):
    if eps is not None:
        ax_acc.text(i, acc_mean[i] + acc_std[i] + 0.15,
                    f"$\\varepsilon={eps}$", ha="center", va="bottom",
                    fontsize=6.5, color="#2ca02c")

ax_acc.set_xticks(x)
ax_acc.set_xticklabels(labels, fontsize=6.5)
ax_acc.set_ylabel("Accuracy (%)")
ax_acc.set_ylim(93.5, 98.5)
ax_acc.yaxis.set_major_locator(ticker.MultipleLocator(1))
ax_f1.set_ylabel("Macro-F1")
ax_f1.set_ylim(0.88, 0.97)
ax_f1.yaxis.set_major_locator(ticker.MultipleLocator(0.02))

ax_acc.set_title("Privacy–Utility Trade-off (3-seed mean ± std)")
ax_acc.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.5)

# combined legend
lines = [bars_acc, bars_f1]
labs  = [b.get_label() for b in lines]
ax_acc.legend(lines, labs, loc="lower left", framealpha=0.85,
              edgecolor="0.7", fontsize=6.5)

fig4.tight_layout(pad=0.5)
fig4_path = os.path.join(OUT, "fig4_dp_tradeoff.png")
fig4.savefig(fig4_path)
plt.close(fig4)
print(f"Saved: {fig4_path}")
