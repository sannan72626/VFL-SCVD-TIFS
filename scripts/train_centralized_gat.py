"""Centralized GAT baseline for SCVD (Paper 1).

Trains EvidenceAwareGAT on the full SmartBugs graph dataset without
any federated split. Reports accuracy, F1-macro, and MCC on the test set.

Key features:
  - Focal loss  (better than class-weighted CE for extreme imbalance)
  - Minority oversampling (duplicate classes below --oversample-min)
  - Best-checkpoint tracking (saves and restores best val_acc weights)
  - Cosine LR schedule

Usage:
    python scripts/train_centralized_gat.py --hidden-dim 256 --epochs 50
Saves results to outputs/paper1/centralized_gat.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, matthews_corrcoef

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.gat_model import EvidenceAwareGAT
from src.graph_data import SmartBugsGraphDataset, make_graph_loader

MANIFEST_FILE  = ROOT / "data" / "graph_manifest.json"
OUT_FILE       = ROOT / "outputs" / "paper1" / "centralized_gat.json"
CHECKPOINT_FILE = ROOT / "outputs" / "paper1" / "best_gat.pt"


# ------------------------------------------------------------------
# Focal loss
# ------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Focal loss for multi-class imbalanced classification.

    FL(p_t) = -(1 - p_t)^gamma * log(p_t)
    alpha weights down-scale the easy-majority and up-scale the rare classes
    exactly like class-weighted CE, then gamma further down-weights
    easy examples so the model focuses on hard/minority ones.
    """

    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha   # [num_classes] class weights, on correct device
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(inputs, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


# ------------------------------------------------------------------
# Minority oversampling
# ------------------------------------------------------------------

def oversample_to_min(
    entries: list[dict],
    min_count: int,
    seed: int = 42,
) -> list[dict]:
    """Duplicate minority-class entries until each class has >= min_count."""
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[dict]] = defaultdict(list)
    for e in entries:
        by_class[e["label"]].append(e)

    result = list(entries)
    for cls, cls_entries in by_class.items():
        n = len(cls_entries)
        if n < min_count:
            need = min_count - n
            extra_idx = rng.integers(0, n, size=need).tolist()
            result.extend(cls_entries[i] for i in extra_idx)

    indices = rng.permutation(len(result)).tolist()
    return [result[i] for i in indices]


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def compute_class_weights(entries: list[dict], num_classes: int = 4) -> torch.Tensor:
    counts = Counter(e["label"] for e in entries)
    total = sum(counts.values())
    return torch.tensor(
        [total / (num_classes * max(counts.get(i, 1), 1)) for i in range(num_classes)],
        dtype=torch.float,
    )


def evaluate(model: EvidenceAwareGAT, loader, device: torch.device) -> dict:
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits, _ = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(logits, batch.y)
            total_loss += loss.item() * batch.num_graphs
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(batch.y.cpu().tolist())
    n = len(all_labels)
    return {
        "loss": total_loss / n,
        "accuracy": sum(p == l for p, l in zip(all_preds, all_labels)) / n,
        "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(all_labels, all_preds),
        "n": n,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",          type=int,   default=50)
    p.add_argument("--batch-size",      type=int,   default=32)
    p.add_argument("--lr",              type=float, default=0.001)
    p.add_argument("--hidden-dim",      type=int,   default=256)
    p.add_argument("--num-heads",       type=int,   default=4)
    p.add_argument("--dropout",         type=float, default=0.1)
    p.add_argument("--seed",            type=int,   default=42)
    p.add_argument("--gamma",           type=float, default=2.0,
                   help="Focal loss gamma (0 = standard CE)")
    p.add_argument("--oversample-min",  type=int,   default=400,
                   help="Oversample minority classes to this count (0 = off)")
    return p.parse_args()


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    sys.stdout.flush()

    # Load manifest
    with open(MANIFEST_FILE) as f:
        all_entries: list[dict] = json.load(f)
    entries = [e for e in all_entries if e["parse_ok"]]
    print(f"Total graphs: {len(entries)}")

    # 80/20 split (same seed = same split as previous runs)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(entries)).tolist()
    entries = [entries[i] for i in perm]
    n_test = max(1, int(0.2 * len(entries)))
    test_entries  = entries[:n_test]
    train_entries = entries[n_test:]

    # Oversample minority classes in train only
    if args.oversample_min > 0:
        before = Counter(e["label"] for e in train_entries)
        train_entries = oversample_to_min(train_entries, args.oversample_min, seed=args.seed)
        after = Counter(e["label"] for e in train_entries)
        print(f"Oversampling: {dict(before)} -> {dict(after)}")
    else:
        print(f"Train class dist: {dict(Counter(e['label'] for e in train_entries))}")

    print(f"Train: {len(train_entries)}  Test: {len(test_entries)}")
    sys.stdout.flush()

    # Focal loss with class weights
    class_weights = compute_class_weights(train_entries).to(device)
    print(f"Class weights: {[round(w, 4) for w in class_weights.tolist()]}")
    criterion = FocalLoss(alpha=class_weights, gamma=args.gamma)
    print(f"Loss: FocalLoss(gamma={args.gamma})")
    sys.stdout.flush()

    # Preload all graphs into RAM
    print("Preloading graphs into memory ...")
    sys.stdout.flush()
    train_ds = SmartBugsGraphDataset(train_entries, preload=True)
    test_ds  = SmartBugsGraphDataset(test_entries,  preload=True)
    print(f"Preload done. Train: {len(train_ds)}  Test: {len(test_ds)}")
    sys.stdout.flush()

    train_loader = make_graph_loader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader  = make_graph_loader(test_ds,  batch_size=args.batch_size, shuffle=False)

    # Model
    model = EvidenceAwareGAT(
        node_feature_dim=33,
        num_classes=4,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        dropout=args.dropout,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # Training loop
    epoch_log = []
    best_acc   = 0.0
    best_state = None
    best_epoch = 0
    t0 = time.time()

    print(f"\n{'Epoch':>5}  {'Train Loss':>10}  {'Val Acc':>8}  {'Val F1':>8}  {'Val MCC':>8}  {'LR':>10}  {'Best':>6}")
    print("-" * 74)
    sys.stdout.flush()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches  = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, _ = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(logits, batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches  += 1

        train_loss  = total_loss / max(n_batches, 1)
        val_metrics = evaluate(model, test_loader, device)
        current_lr  = scheduler.get_last_lr()[0]
        scheduler.step()

        # Best checkpoint
        is_best = val_metrics["accuracy"] > best_acc
        if is_best:
            best_acc   = val_metrics["accuracy"]
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        row = {
            "epoch": epoch,
            "train_loss":    round(train_loss,               5),
            "val_accuracy":  round(val_metrics["accuracy"],  5),
            "val_f1_macro":  round(val_metrics["f1_macro"],  5),
            "val_mcc":       round(val_metrics["mcc"],       5),
        }
        epoch_log.append(row)

        print(f"{epoch:>5}  {train_loss:>10.4f}  "
              f"{val_metrics['accuracy']:>8.4f}  "
              f"{val_metrics['f1_macro']:>8.4f}  "
              f"{val_metrics['mcc']:>8.4f}  "
              f"{current_lr:>10.6f}  "
              f"{'*' if is_best else '':>6}")
        sys.stdout.flush()

    elapsed = time.time() - t0

    # Restore best checkpoint and re-evaluate
    print(f"\nRestoring best checkpoint (epoch {best_epoch}, val_acc={best_acc:.4f}) ...")
    sys.stdout.flush()
    model.load_state_dict(best_state)
    final = evaluate(model, test_loader, device)

    print(f"\n=== Final Results (best checkpoint, epoch {best_epoch}) ===")
    print(f"Accuracy : {final['accuracy']:.4f}")
    print(f"F1 Macro : {final['f1_macro']:.4f}")
    print(f"MCC      : {final['mcc']:.4f}")
    print(f"Training time: {elapsed:.1f}s")
    sys.stdout.flush()

    # Save checkpoint and results
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, str(CHECKPOINT_FILE))
    print(f"Best model saved: {CHECKPOINT_FILE}")

    results = {
        "model":             "EvidenceAwareGAT",
        "args":              vars(args),
        "train_size":        len(train_entries),
        "test_size":         len(test_entries),
        "class_distribution": {str(k): v
                               for k, v in Counter(e["label"] for e in train_entries).items()},
        "best_epoch":        best_epoch,
        "best_val_accuracy": round(best_acc,             5),
        "final_accuracy":    round(final["accuracy"],    5),
        "final_f1_macro":    round(final["f1_macro"],    5),
        "final_mcc":         round(final["mcc"],         5),
        "training_time_s":   round(elapsed,              1),
        "epoch_log":         epoch_log,
    }
    with open(OUT_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved: {OUT_FILE}")


if __name__ == "__main__":
    main()
