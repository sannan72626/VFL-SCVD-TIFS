"""Plotting utilities for the FL-SCVD simulation.

Reads the per-round CSV produced by `fl_loop.py` and writes three figures:
  - accuracy_curve.png       global accuracy vs. round
  - loss_curve.png           global eval loss vs. round
  - verification_outcomes.png pie / bar of finalized vs. rejected rounds

Can be re-run standalone after a simulation finishes:
    python -m src.plots --results-dir outputs/results --figures-dir outputs/figures
"""

from __future__ import annotations

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt


def read_round_metrics(path: str) -> list[dict]:
    rows: list[dict] = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def plot_accuracy(rows: list[dict], out_path: str) -> None:
    if not rows:
        return
    rounds = [int(r["round"]) for r in rows]
    acc = [float(r["accuracy"]) for r in rows]
    f1 = [float(r["f1_macro"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(rounds, acc, marker="o", label="Accuracy")
    ax.plot(rounds, f1, marker="s", label="Macro-F1")
    ax.set_xlabel("Round")
    ax.set_ylabel("Score")
    ax.set_title("Global model performance per round")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_loss(rows: list[dict], out_path: str) -> None:
    if not rows:
        return
    rounds = [int(r["round"]) for r in rows]
    losses = [float(r["eval_loss"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(rounds, losses, marker="o", color="#993C1D")
    ax.set_xlabel("Round")
    ax.set_ylabel("Eval loss")
    ax.set_title("Global model eval loss per round")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_verification(rows: list[dict], out_path: str) -> None:
    if not rows:
        return
    finalized = sum(1 for r in rows if r["finalized"].lower() == "true")
    rejected = len(rows) - finalized
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["Finalized", "Rejected"], [finalized, rejected],
                  color=["#1D9E75", "#A32D2D"])
    ax.set_ylabel("Number of rounds")
    ax.set_title("Validator committee outcomes")
    for bar in bars:
        h = bar.get_height()
        ax.annotate(str(int(h)), xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points", ha="center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_all(results_dir: str, figures_dir: str) -> None:
    os.makedirs(figures_dir, exist_ok=True)
    rows = read_round_metrics(os.path.join(results_dir, "round_metrics.csv"))
    plot_accuracy(rows, os.path.join(figures_dir, "accuracy_curve.png"))
    plot_loss(rows, os.path.join(figures_dir, "loss_curve.png"))
    plot_verification(rows, os.path.join(figures_dir, "verification_outcomes.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--figures-dir", required=True)
    args = parser.parse_args()
    generate_all(args.results_dir, args.figures_dir)
    print(f"Figures written to {args.figures_dir}")
