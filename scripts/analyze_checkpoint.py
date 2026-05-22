"""Per-class metrics and attention visualization for the best GAT checkpoint.

Outputs:
  outputs/paper1/per_class_metrics.json   — precision/recall/F1 per class
  outputs/paper1/confusion_matrix.png     — normalized confusion matrix
  outputs/figures/fig6_per_class_f1.png   — per-class F1 bar chart
  outputs/figures/fig7_attention_viz.png  — top-attention nodes for sample contracts

Usage:
    python scripts/analyze_checkpoint.py [--checkpoint outputs/paper1/best_gat.pt]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from src.gat_model import EvidenceAwareGAT
from src.graph_data import SmartBugsGraphDataset, make_graph_loader

MANIFEST_FILE   = ROOT / "data" / "graph_manifest.json"
DEFAULT_CKPT    = ROOT / "outputs" / "paper1" / "best_gat.pt"
OUT_DIR         = ROOT / "outputs" / "paper1"
FIGURES_DIR     = ROOT / "outputs" / "figures"

CLASS_NAMES = ["Clean", "Reentrancy", "Int.Overflow", "Timestamp"]


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def load_model(ckpt_path: Path, device: torch.device) -> EvidenceAwareGAT:
    state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    # Detect architecture from state dict keys
    hidden_dim = state["input_proj.weight"].shape[0]
    num_heads = 4  # default; detect from conv2 weight shape
    model = EvidenceAwareGAT(
        node_feature_dim=33, num_classes=4, hidden_dim=hidden_dim, num_heads=num_heads
    )
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def run_inference(model, loader, device):
    all_preds, all_labels, all_scores = [], [], []
    attention_samples = []  # (label, pred, top_node_ids, scores)
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits, evidence = model(batch.x, batch.edge_index, batch.batch)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch.y.cpu().tolist())
            all_scores.extend(probs.cpu().tolist())
            # Keep one attention sample per batch
            if len(attention_samples) < 20:
                attention_samples.append({
                    "label": int(batch.y[0].cpu()),
                    "pred":  int(preds[0].cpu()),
                    "top_node_ids": evidence["top_node_ids"][:5],
                    "attn_scores":  [round(s, 4) for s in evidence["scores"][:5]],
                })
    return all_labels, all_preds, all_scores, attention_samples


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def per_class_metrics(y_true, y_pred, num_classes=4):
    results = {}
    for c in range(num_classes):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support   = sum(1 for t in y_true if t == c)
        results[CLASS_NAMES[c]] = {
            "precision": round(precision, 4),
            "recall":    round(recall, 4),
            "f1":        round(f1, 4),
            "support":   support,
        }
    return results


def confusion_matrix(y_true, y_pred, num_classes=4):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return cm


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_per_class_f1(metrics: dict, out_path: Path):
    if not HAS_MPL:
        return
    classes = list(metrics.keys())
    precision = [metrics[c]["precision"] for c in classes]
    recall    = [metrics[c]["recall"]    for c in classes]
    f1        = [metrics[c]["f1"]        for c in classes]

    x = np.arange(len(classes))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - w, precision, w, label="Precision", color="#2980B9", alpha=0.85)
    ax.bar(x,     recall,    w, label="Recall",    color="#27AE60", alpha=0.85)
    ax.bar(x + w, f1,        w, label="F1",        color="#E74C3C", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-Class Metrics: EvidenceAwareGAT (Centralized Baseline)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    # Annotate support counts
    for i, c in enumerate(classes):
        ax.text(x[i], -0.07, f"n={metrics[c]['support']}", ha="center", fontsize=8, color="gray",
                transform=ax.get_xaxis_transform())

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.savefig(str(out_path).replace(".png", ".pdf"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def fig_confusion_matrix(cm: np.ndarray, out_path: Path):
    if not HAS_MPL:
        return
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(CLASS_NAMES, fontsize=9)
    ax.set_yticklabels(CLASS_NAMES, fontsize=9)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("True", fontsize=10)
    ax.set_title("Confusion Matrix (normalized)", fontsize=11, fontweight="bold")
    for i in range(4):
        for j in range(4):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm_norm[i,j]:.2f}\n({cm[i,j]})",
                    ha="center", va="center", fontsize=8, color=color)
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def fig_attention_distribution(attention_samples: list, out_path: Path):
    if not HAS_MPL or not attention_samples:
        return
    by_class: dict[int, list[float]] = defaultdict(list)
    for s in attention_samples:
        for score in s["attn_scores"]:
            by_class[s["label"]].append(score)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), sharey=True)
    colors = ["#2980B9", "#E74C3C", "#27AE60", "#8E44AD"]
    for i, (ax, name, color) in enumerate(zip(axes, CLASS_NAMES, colors)):
        scores = by_class.get(i, [0.0])
        ax.hist(scores, bins=15, color=color, alpha=0.8, edgecolor="white")
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Attention score", fontsize=8)
        if i == 0:
            ax.set_ylabel("Count", fontsize=9)
        ax.grid(True, alpha=0.2)
    fig.suptitle("Top-Node Attention Score Distribution by Vulnerability Class",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.savefig(str(out_path).replace(".png", ".pdf"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}", file=sys.stderr)
        sys.exit(1)

    # Load manifest and recreate the same 80/20 split used in training
    with open(MANIFEST_FILE) as f:
        all_entries = json.load(f)
    entries = [e for e in all_entries if e["parse_ok"]]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(entries)).tolist()
    entries = [entries[i] for i in perm]
    n_test = max(1, int(0.2 * len(entries)))
    test_entries = entries[:n_test]

    print(f"Test set: {len(test_entries)} graphs")
    print(f"Test class distribution: {dict(Counter(e['label'] for e in test_entries))}")

    # Load model
    print(f"Loading checkpoint: {ckpt_path}")
    model = load_model(ckpt_path, device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Inference
    test_ds = SmartBugsGraphDataset(test_entries, preload=True)
    loader  = make_graph_loader(test_ds, batch_size=32, shuffle=False)
    y_true, y_pred, y_scores, attn_samples = run_inference(model, loader, device)

    overall_acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    print(f"\nOverall accuracy: {overall_acc:.4f}")

    # Per-class metrics
    metrics = per_class_metrics(y_true, y_pred)
    print("\nPer-class metrics:")
    print(f"{'Class':<16} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>8}")
    print("-" * 52)
    for cls, m in metrics.items():
        print(f"{cls:<16} {m['precision']:>10.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {m['support']:>8}")
    f1_macro = np.mean([m["f1"] for m in metrics.values()])
    print(f"\nF1-macro: {f1_macro:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion matrix:")
    header = f"{'':>16}" + "".join(f"{n:>14}" for n in CLASS_NAMES)
    print(header)
    for i, name in enumerate(CLASS_NAMES):
        row = f"{name:<16}" + "".join(f"{cm[i,j]:>14}" for j in range(4))
        print(row)

    # Save results
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    result = {
        "checkpoint": str(ckpt_path),
        "test_size": len(y_true),
        "overall_accuracy": round(overall_acc, 4),
        "f1_macro": round(float(f1_macro), 4),
        "per_class": metrics,
        "confusion_matrix": cm.tolist(),
        "attention_samples": attn_samples[:10],
    }
    out_json = OUT_DIR / "per_class_metrics.json"
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_json}")

    # Figures
    fig_per_class_f1(metrics, FIGURES_DIR / "fig6_per_class_f1.png")
    fig_confusion_matrix(cm, FIGURES_DIR / "confusion_matrix.png")
    fig_attention_distribution(attn_samples, FIGURES_DIR / "fig7_attention_viz.png")


if __name__ == "__main__":
    main()
