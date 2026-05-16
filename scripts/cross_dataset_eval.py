"""Cross-dataset evaluation: train on one dataset, test on the other.

Runs two directions:
  A) Train SmartBugs (80%), test SolidiFI (full)
  B) Train SolidiFI (80%), test SmartBugs (full)

Saves results to outputs/E2_cross_dataset/cross_dataset.json.

Usage:
    python scripts/cross_dataset_eval.py [--epochs 30] [--hidden-dim 256]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, matthews_corrcoef

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.gat_model import EvidenceAwareGAT
from src.graph_data import SmartBugsGraphDataset, make_graph_loader

SB_MANIFEST  = ROOT / "data" / "graph_manifest.json"
SF_MANIFEST  = ROOT / "data" / "solidifi_manifest.json"
OUT_DIR      = ROOT / "outputs" / "E2_cross_dataset"


# ---- focal loss (same as train_centralized_gat.py) --------------------

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        import torch.nn.functional as F
        ce = F.cross_entropy(inputs, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


# ---- helpers ----------------------------------------------------------

def compute_class_weights(entries, num_classes=4):
    counts = Counter(e["label"] for e in entries)
    total = sum(counts.values())
    return torch.tensor(
        [total / (num_classes * max(counts.get(i, 1), 1)) for i in range(num_classes)],
        dtype=torch.float,
    )


def evaluate(model, loader, device):
    model.eval()
    preds, labels = [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits, _ = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(logits, batch.y)
            total_loss += loss.item() * batch.num_graphs
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            labels.extend(batch.y.cpu().tolist())
    n = len(labels)
    return {
        "accuracy":  sum(p == l for p, l in zip(preds, labels)) / n,
        "f1_macro":  f1_score(labels, preds, average="macro", zero_division=0),
        "mcc":       float(matthews_corrcoef(labels, preds)),
        "loss":      total_loss / n,
        "n":         n,
        "class_dist_pred":  {str(k): preds.count(k) for k in range(4)},
        "class_dist_true":  {str(k): labels.count(k) for k in range(4)},
    }


def load_manifest(path):
    with open(path) as f:
        return [e for e in json.load(f) if e["parse_ok"]]


def train_and_eval(
    train_entries, test_entries, args, device, label
):
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(train_entries)).tolist()
    train_entries = [train_entries[i] for i in perm]
    n_val = max(1, int(0.1 * len(train_entries)))
    val_entries   = train_entries[:n_val]
    train_entries = train_entries[n_val:]

    print(f"\n[{label}] Train: {len(train_entries)}  Val: {len(val_entries)}  Test: {len(test_entries)}")
    dist = Counter(e["label"] for e in train_entries)
    print(f"  Train class dist: {dict(dist)}")

    cw = compute_class_weights(train_entries).to(device)
    criterion = FocalLoss(alpha=cw, gamma=args.gamma)

    train_ds = SmartBugsGraphDataset(train_entries, preload=True)
    val_ds   = SmartBugsGraphDataset(val_entries,   preload=True)
    test_ds  = SmartBugsGraphDataset(test_entries,  preload=True)

    train_loader = make_graph_loader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = make_graph_loader(val_ds,   batch_size=args.batch_size, shuffle=False)
    test_loader  = make_graph_loader(test_ds,  batch_size=args.batch_size, shuffle=False)

    model = EvidenceAwareGAT(
        node_feature_dim=33,
        num_classes=4,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    best_val_acc = 0.0
    best_state   = None
    t0 = time.time()

    print(f"{'Ep':>4}  {'Loss':>8}  {'ValAcc':>8}  {'ValF1':>8}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, _ = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(logits, batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        val_m = evaluate(model, val_loader, device)
        if val_m["accuracy"] > best_val_acc:
            best_val_acc = val_m["accuracy"]
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"{epoch:>4}  {total_loss/len(train_loader):>8.4f}  "
                  f"{val_m['accuracy']:>8.4f}  {val_m['f1_macro']:>8.4f}")
        sys.stdout.flush()

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    test_m = evaluate(model, test_loader, device)

    print(f"\n  Test accuracy={test_m['accuracy']:.4f}  F1={test_m['f1_macro']:.4f}  "
          f"MCC={test_m['mcc']:.4f}  time={elapsed:.0f}s")
    return {**test_m, "training_time_s": round(elapsed, 1),
            "best_val_accuracy": round(best_val_acc, 5)}


# ---- main -------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",     type=int,   default=30)
    p.add_argument("--batch-size", type=int,   default=32)
    p.add_argument("--lr",         type=float, default=0.001)
    p.add_argument("--hidden-dim", type=int,   default=256)
    p.add_argument("--num-heads",  type=int,   default=4)
    p.add_argument("--dropout",    type=float, default=0.1)
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--gamma",      type=float, default=2.0)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    sb_all = load_manifest(SB_MANIFEST)
    sf_all = load_manifest(SF_MANIFEST)
    print(f"SmartBugs entries: {len(sb_all)}  SolidiFI entries: {len(sf_all)}")

    # 80/20 split for train-side dataset
    def split80(entries, seed=42):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(entries)).tolist()
        entries = [entries[i] for i in perm]
        n_test = max(1, int(0.2 * len(entries)))
        return entries[n_test:], entries[:n_test]

    sb_train, sb_test = split80(sb_all, args.seed)
    sf_train, sf_test = split80(sf_all, args.seed)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    # Direction A: Train SmartBugs → Test SolidiFI
    print("\n" + "="*60)
    print("Direction A: Train=SmartBugs(80%) → Test=SolidiFI(full)")
    print("="*60)
    res_a = train_and_eval(sb_train, sf_all, args, device, "SB->SF")
    results["SB_train_SF_test"] = {
        "train_dataset": "SmartBugs",
        "test_dataset":  "SolidiFI",
        "train_size":    len(sb_train),
        "test_size":     len(sf_all),
        **res_a,
    }

    # Direction B: Train SolidiFI → Test SmartBugs
    print("\n" + "="*60)
    print("Direction B: Train=SolidiFI(80%) → Test=SmartBugs(full)")
    print("="*60)
    res_b = train_and_eval(sf_train, sb_all, args, device, "SF->SB")
    results["SF_train_SB_test"] = {
        "train_dataset": "SolidiFI",
        "test_dataset":  "SmartBugs",
        "train_size":    len(sf_train),
        "test_size":     len(sb_all),
        **res_b,
    }

    out_path = OUT_DIR / "cross_dataset.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {out_path}")

    print("\n=== Cross-Dataset Summary ===")
    for key, r in results.items():
        print(f"{key}: acc={r['accuracy']:.4f}  F1={r['f1_macro']:.4f}  MCC={r['mcc']:.4f}")


if __name__ == "__main__":
    main()
