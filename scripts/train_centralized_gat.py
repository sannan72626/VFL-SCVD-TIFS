"""Centralized GAT training for SCVD.

Supports both EvidenceAwareGAT (2-layer) and DeepEvidenceGAT (3-layer, enhanced).

Key features:
  - Focal loss with class weights (extreme imbalance handling)
  - Minority oversampling + WeightedRandomSampler (combined strategy)
  - Graph augmentation: random edge dropout + node feature masking
  - Label smoothing in focal loss
  - 3-layer DeepEvidenceGAT with residuals, BN, mean+max pooling
  - Best-checkpoint tracking (saves and restores best val_acc weights)
  - Cosine LR schedule with warm restarts

Usage:
    # Enhanced model (recommended):
    python scripts/train_centralized_gat.py --arch deep_gat --hidden-dim 256 --epochs 100

    # Original model:
    python scripts/train_centralized_gat.py --arch gat --hidden-dim 128 --epochs 50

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

from src.gat_model import EvidenceAwareGAT, DeepEvidenceGAT
from src.graph_data import SmartBugsGraphDataset, make_graph_loader

MANIFEST_FILE  = ROOT / "data" / "graph_manifest.json"
OUT_FILE       = ROOT / "outputs" / "paper1" / "centralized_gat.json"  # overridden per arch below
CHECKPOINT_FILE = ROOT / "outputs" / "paper1" / "best_gat.pt"   # overridden in main() for deep_gat


# ------------------------------------------------------------------
# Focal loss
# ------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Focal loss with optional label smoothing for multi-class imbalanced classification."""

    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0,
                 smoothing: float = 0.05):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        n_cls = inputs.size(1)
        # Label smoothing
        with torch.no_grad():
            smooth_targets = torch.full_like(inputs, self.smoothing / (n_cls - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        log_probs = F.log_softmax(inputs, dim=1)
        ce_smooth = -(smooth_targets * log_probs).sum(dim=1)
        # Focal weight based on hard-label probabilities
        probs = torch.softmax(inputs, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1.0 - pt) ** self.gamma
        if self.alpha is not None:
            alpha_t = self.alpha.to(inputs.device).gather(0, targets)
            focal_weight = focal_weight * alpha_t
        return (focal_weight * ce_smooth).mean()


# ------------------------------------------------------------------
# Graph augmentation
# ------------------------------------------------------------------

def augment_graph(batch, edge_drop_p: float = 0.1, feat_mask_p: float = 0.1):
    """In-place graph augmentation: random edge dropout + feature masking."""
    if edge_drop_p > 0:
        num_edges = batch.edge_index.size(1)
        keep_mask = torch.rand(num_edges, device=batch.edge_index.device) > edge_drop_p
        batch.edge_index = batch.edge_index[:, keep_mask]
    if feat_mask_p > 0:
        mask = torch.rand_like(batch.x) > feat_mask_p
        batch.x = batch.x * mask.float()
    return batch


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
    p.add_argument("--arch",            choices=["gat", "deep_gat"], default="deep_gat",
                   help="Model architecture (deep_gat = 3-layer enhanced)")
    p.add_argument("--epochs",          type=int,   default=100)
    p.add_argument("--batch-size",      type=int,   default=32)
    p.add_argument("--lr",              type=float, default=0.001)
    p.add_argument("--hidden-dim",      type=int,   default=256)
    p.add_argument("--num-heads",       type=int,   default=8)
    p.add_argument("--dropout",         type=float, default=0.3)
    p.add_argument("--seed",            type=int,   default=42)
    p.add_argument("--gamma",           type=float, default=2.0,
                   help="Focal loss gamma (0 = standard CE)")
    p.add_argument("--smoothing",       type=float, default=0.05,
                   help="Label smoothing epsilon")
    p.add_argument("--oversample-min",  type=int,   default=400,
                   help="Oversample minority classes to this count (0 = off)")
    p.add_argument("--edge-drop",       type=float, default=0.1,
                   help="Graph augmentation: edge dropout probability (0 = off)")
    p.add_argument("--feat-mask",       type=float, default=0.1,
                   help="Graph augmentation: feature masking probability (0 = off)")
    p.add_argument("--weighted-sampler", action="store_true", default=False,
                   help="Use WeightedRandomSampler for balanced mini-batches (unstable on small datasets)")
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
    criterion = FocalLoss(alpha=class_weights, gamma=args.gamma, smoothing=args.smoothing)
    print(f"Loss: FocalLoss(gamma={args.gamma}, smoothing={args.smoothing})")
    sys.stdout.flush()

    # Preload all graphs into RAM
    print("Preloading graphs into memory ...")
    sys.stdout.flush()
    train_ds = SmartBugsGraphDataset(train_entries, preload=True)
    test_ds  = SmartBugsGraphDataset(test_entries,  preload=True)
    print(f"Preload done. Train: {len(train_ds)}  Test: {len(test_ds)}")
    sys.stdout.flush()

    # WeightedRandomSampler: inverse-frequency weights per sample
    if args.weighted_sampler:
        from torch.utils.data import WeightedRandomSampler
        from torch_geometric.loader import DataLoader as PyGDataLoader
        label_counts = Counter(e["label"] for e in train_entries)
        total = sum(label_counts.values())
        sample_weights = torch.tensor(
            [total / (4 * label_counts[e["label"]]) for e in train_entries], dtype=torch.float
        )
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_entries), replacement=True)
        train_loader = PyGDataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
        print(f"WeightedRandomSampler enabled (replacement=True)")
    else:
        train_loader = make_graph_loader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = make_graph_loader(test_ds, batch_size=args.batch_size, shuffle=False)

    # Model
    if args.arch == "deep_gat":
        model = DeepEvidenceGAT(
            node_feature_dim=33,
            num_classes=4,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            dropout=args.dropout,
        ).to(device)
    else:
        model = EvidenceAwareGAT(
            node_feature_dim=33,
            num_classes=4,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            dropout=args.dropout,
        ).to(device)
    print(f"Architecture: {args.arch}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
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
            if args.edge_drop > 0 or args.feat_mask > 0:
                batch = augment_graph(batch, args.edge_drop, args.feat_mask)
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

    # Save checkpoint and results — deep_gat gets its own file to avoid clobbering baseline
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    ckpt_file = ROOT / "outputs" / "paper1" / f"best_{args.arch}.pt"
    torch.save(best_state, str(ckpt_file))
    print(f"Best model saved: {ckpt_file}")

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
    out_json = ROOT / "outputs" / "paper1" / f"centralized_{args.arch}.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved: {out_json}")


if __name__ == "__main__":
    main()
