"""Train GAT on function-level AAST graphs (BAST-style).

Uses function_manifest.json produced by data/build_function_dataset.py.
Node features: 41-dim (32 type one-hot + 1 depth + 8 security features).
Edge types stored in edge_attr but model uses edge_index only (GATConv).

Key differences from train_centralized_gat.py:
  - node_feature_dim=41 (was 33)
  - Reads function_manifest.json (many more entries)
  - No oversample needed (function-level is already large)
  - Batch size 64 (more data, smaller graphs)

Usage:
    python scripts/train_function_gat.py --arch gat --epochs 100
    python scripts/train_function_gat.py --arch deep_gat --epochs 100

Saves: outputs/paper1/function_{arch}.json
       outputs/paper1/best_function_{arch}.pt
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

from src.gat_model import EvidenceAwareGAT, DeepEvidenceGAT, FunctionGAT
from src.graph_data import SmartBugsGraphDataset, make_graph_loader

MANIFEST_FILE         = ROOT / "data" / "function_manifest.json"
MANIFEST_REFINED_FILE = ROOT / "data" / "function_manifest_refined.json"
MANIFEST_SLITHER_FILE = ROOT / "data" / "function_manifest_slither.json"
OUT_DIR               = ROOT / "outputs" / "paper1"


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, smoothing=0.05):
        super().__init__()
        self.alpha    = alpha
        self.gamma    = gamma
        self.smoothing = smoothing

    def forward(self, inputs, targets):
        n_cls = inputs.size(1)
        with torch.no_grad():
            smooth = torch.full_like(inputs, self.smoothing / (n_cls - 1))
            smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        log_probs = F.log_softmax(inputs, dim=1)
        ce = -(smooth * log_probs).sum(dim=1)
        probs = torch.softmax(inputs, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_w = (1.0 - pt) ** self.gamma
        if self.alpha is not None:
            alpha_t = self.alpha.to(inputs.device).gather(0, targets)
            focal_w = focal_w * alpha_t
        return (focal_w * ce).mean()


def augment_graph(batch, edge_drop_p=0.1, feat_mask_p=0.1):
    if edge_drop_p > 0 and batch.edge_index.size(1) > 0:
        keep = torch.rand(batch.edge_index.size(1),
                          device=batch.edge_index.device) > edge_drop_p
        batch.edge_index = batch.edge_index[:, keep]
        if hasattr(batch, "edge_attr") and batch.edge_attr is not None:
            batch.edge_attr = batch.edge_attr[keep]
    if feat_mask_p > 0:
        mask = torch.rand_like(batch.x) > feat_mask_p
        batch.x = batch.x * mask.float()
    return batch


def oversample_to_min(entries, min_count, seed=42):
    rng = np.random.default_rng(seed)
    by_class = defaultdict(list)
    for e in entries:
        by_class[e["label"]].append(e)
    result = list(entries)
    for cls, cls_entries in by_class.items():
        n = len(cls_entries)
        if n < min_count:
            extra = rng.integers(0, n, size=min_count - n).tolist()
            result.extend(cls_entries[i] for i in extra)
    perm = rng.permutation(len(result)).tolist()
    return [result[i] for i in perm]


def compute_class_weights(entries, num_classes=4):
    counts = Counter(e["label"] for e in entries)
    total  = sum(counts.values())
    return torch.tensor(
        [total / (num_classes * max(counts.get(i, 1), 1)) for i in range(num_classes)],
        dtype=torch.float,
    )


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    criterion  = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits, _ = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(logits, batch.y)
            total_loss += loss.item() * batch.num_graphs
            all_preds.extend(logits.argmax(1).cpu().tolist())
            all_labels.extend(batch.y.cpu().tolist())
    n = len(all_labels)
    return {
        "loss":     total_loss / n,
        "accuracy": sum(p == l for p, l in zip(all_preds, all_labels)) / n,
        "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "mcc":      matthews_corrcoef(all_labels, all_preds),
        "n":        n,
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch",         choices=["gat", "deep_gat", "function_gat"], default="function_gat")
    p.add_argument("--epochs",       type=int,   default=100)
    p.add_argument("--batch-size",   type=int,   default=64)
    p.add_argument("--lr",           type=float, default=0.001)
    p.add_argument("--hidden-dim",   type=int,   default=256)
    p.add_argument("--num-heads",    type=int,   default=8)
    p.add_argument("--dropout",      type=float, default=0.3)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--gamma",        type=float, default=2.0)
    p.add_argument("--smoothing",    type=float, default=0.05)
    p.add_argument("--oversample-min", type=int, default=0,
                   help="Oversample minority classes (0=off; start with 0 since fn-level has more data)")
    p.add_argument("--edge-drop",      type=float, default=0.1)
    p.add_argument("--feat-mask",      type=float, default=0.1)
    p.add_argument("--refined-labels", action="store_true",
                   help="Use function_manifest_refined.json (security-flag-verified labels)")
    p.add_argument("--slither-labels", action="store_true",
                   help="Use function_manifest_slither.json (Slither+name-based function-level labels)")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    sys.stdout.flush()

    if args.slither_labels:
        manifest = MANIFEST_SLITHER_FILE
    elif args.refined_labels:
        manifest = MANIFEST_REFINED_FILE
    else:
        manifest = MANIFEST_FILE
    if not manifest.exists():
        print(f"ERROR: {manifest} not found.")
        if args.slither_labels:
            print("Run: python data/build_slither_manifest.py")
        elif args.refined_labels:
            print("Run: python data/build_refined_manifest.py")
        else:
            print("Run: python data/build_function_dataset.py")
        sys.exit(1)

    with open(manifest) as f:
        all_entries = [e for e in json.load(f) if e.get("parse_ok", True)]
    if args.slither_labels:
        print("Using SLITHER labels (Slither+name-based function-level labels)")
    elif args.refined_labels:
        print("Using REFINED labels (security-flag-verified)")

    print(f"Total function graphs: {len(all_entries)}")
    dist_all = Counter(e["label"] for e in all_entries)
    print(f"Class dist: {dict(dist_all)}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(all_entries)).tolist()
    all_entries = [all_entries[i] for i in perm]

    n_test       = max(1, int(0.15 * len(all_entries)))
    n_val        = max(1, int(0.15 * len(all_entries)))
    test_entries = all_entries[:n_test]
    val_entries  = all_entries[n_test:n_test + n_val]
    train_entries = all_entries[n_test + n_val:]

    if args.oversample_min > 0:
        before = Counter(e["label"] for e in train_entries)
        train_entries = oversample_to_min(train_entries, args.oversample_min, seed=args.seed)
        after = Counter(e["label"] for e in train_entries)
        print(f"Oversampling: {dict(before)} -> {dict(after)}")

    print(f"Train: {len(train_entries)}  Val: {len(val_entries)}  Test: {len(test_entries)}")
    sys.stdout.flush()

    class_weights = compute_class_weights(train_entries).to(device)
    print(f"Class weights: {[round(w, 4) for w in class_weights.tolist()]}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    print("Preloading function graphs into memory ...")
    sys.stdout.flush()
    train_ds = SmartBugsGraphDataset(train_entries, preload=True)
    val_ds   = SmartBugsGraphDataset(val_entries,   preload=True)
    test_ds  = SmartBugsGraphDataset(test_entries,  preload=True)
    print("Preload done.")
    sys.stdout.flush()

    train_loader = make_graph_loader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = make_graph_loader(val_ds,   batch_size=args.batch_size, shuffle=False)
    test_loader  = make_graph_loader(test_ds,  batch_size=args.batch_size, shuffle=False)

    NODE_FEAT_DIM = 41   # 33 + 8 security features

    if args.arch == "deep_gat":
        model = DeepEvidenceGAT(
            node_feature_dim=NODE_FEAT_DIM, num_classes=4,
            hidden_dim=args.hidden_dim, num_heads=args.num_heads, dropout=args.dropout,
        ).to(device)
    elif args.arch == "function_gat":
        model = FunctionGAT(
            node_feature_dim=NODE_FEAT_DIM, num_classes=4,
            hidden_dim=args.hidden_dim, num_heads=args.num_heads, dropout=args.dropout,
        ).to(device)
    else:
        model = EvidenceAwareGAT(
            node_feature_dim=NODE_FEAT_DIM, num_classes=4,
            hidden_dim=args.hidden_dim, num_heads=args.num_heads, dropout=args.dropout,
        ).to(device)

    print(f"Architecture: {args.arch}  Params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    epoch_log  = []
    best_score = 0.0   # tracks val_f1_macro for refined runs, val_accuracy otherwise
    best_state = None
    best_epoch = 0
    t0 = time.time()

    print(f"\n{'Epoch':>5}  {'TrainLoss':>10}  {'ValAcc':>8}  {'ValF1':>8}  "
          f"{'ValMCC':>8}  {'LR':>10}  {'Best':>5}")
    print("-" * 72)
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

        train_loss = total_loss / max(n_batches, 1)
        val        = evaluate(model, val_loader, device)
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()

        track_metric = val["f1_macro"] if (args.refined_labels or args.slither_labels) else val["accuracy"]
        is_best = track_metric > best_score
        if is_best:
            best_score = track_metric
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        epoch_log.append({
            "epoch":        epoch,
            "train_loss":   round(train_loss,        5),
            "val_accuracy": round(val["accuracy"],   5),
            "val_f1_macro": round(val["f1_macro"],   5),
            "val_mcc":      round(val["mcc"],        5),
        })

        print(f"{epoch:>5}  {train_loss:>10.4f}  {val['accuracy']:>8.4f}  "
              f"{val['f1_macro']:>8.4f}  {val['mcc']:>8.4f}  "
              f"{current_lr:>10.6f}  {'*' if is_best else '':>5}")
        sys.stdout.flush()

    elapsed = time.time() - t0

    metric_name = "val_f1" if (args.refined_labels or args.slither_labels) else "val_acc"
    print(f"\nRestoring best checkpoint (epoch {best_epoch}, {metric_name}={best_score:.4f}) ...")
    model.load_state_dict(best_state)
    final = evaluate(model, test_loader, device)

    print(f"\n=== Final Results — {args.arch} function-level (epoch {best_epoch}) ===")
    print(f"Accuracy : {final['accuracy']:.4f}")
    print(f"F1 Macro : {final['f1_macro']:.4f}")
    print(f"MCC      : {final['mcc']:.4f}")
    print(f"Training time: {elapsed:.1f}s")
    sys.stdout.flush()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.slither_labels:
        run_tag = f"slither_{args.arch}"
    elif args.refined_labels:
        run_tag = f"refined_{args.arch}"
    else:
        run_tag = f"function_{args.arch}"
    ckpt_file = OUT_DIR / f"best_{run_tag}.pt"
    torch.save(best_state, str(ckpt_file))

    results = {
        "model":             f"FunctionLevel_{args.arch}{'_slither' if args.slither_labels else ('_refined' if args.refined_labels else '')}",
        "node_feature_dim":  NODE_FEAT_DIM,
        "args":              vars(args),
        "total_functions":   len(all_entries),
        "train_size":        len(train_entries),
        "val_size":          len(val_entries),
        "test_size":         len(test_entries),
        "class_dist_all":    {str(k): v for k, v in dist_all.items()},
        "best_epoch":        best_epoch,
        "best_val_score":    round(best_score,         5),
        "final_accuracy":    round(final["accuracy"],  5),
        "final_f1_macro":    round(final["f1_macro"],  5),
        "final_mcc":         round(final["mcc"],       5),
        "training_time_s":   round(elapsed,            1),
        "epoch_log":         epoch_log,
    }
    out_json = OUT_DIR / f"{run_tag}.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved: {out_json}")


if __name__ == "__main__":
    main()
