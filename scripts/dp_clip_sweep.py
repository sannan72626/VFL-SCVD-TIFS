"""DP gradient clipping norm sweep to find the best privacy-utility tradeoff.

Runs centralized training at sigma=0.1 (epsilon~51282) with four clip norms:
  0.1, 0.5, 1.0, 5.0

At clip_norm=1.0 with sigma=0.1 the model collapses (acc~0.61).
Tighter clipping (0.1) means noise dominates; looser (5.0) means less distortion.
The optimal clip norm is where noise magnitude (sigma * clip_norm) is smallest
relative to the true gradient signal.

Usage:
    python scripts/dp_clip_sweep.py
Output: outputs/dp_clip_sweep/results.json
"""

from __future__ import annotations

import copy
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

from src.gat_model import DeepEvidenceGAT
from src.graph_data import SmartBugsGraphDataset, make_graph_loader

MANIFEST_FILE = ROOT / "data" / "graph_manifest.json"
OUT_DIR       = ROOT / "outputs" / "dp_clip_sweep"
EPOCHS        = 50
BATCH_SIZE    = 32
LR            = 0.001
SIGMA         = 0.1
SEED          = 42
NUM_CLASSES   = 4


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def clip_and_add_noise(model, global_state, clip_norm: float, sigma: float, device):
    """Clip and noise the weight delta (DP mechanism applied to full update)."""
    local_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    delta = {k: local_state[k] - global_state[k] for k in local_state}
    # Clip delta
    total_norm = sum((d ** 2).sum().item() for d in delta.values()) ** 0.5
    clip_coef = min(1.0, clip_norm / (total_norm + 1e-8))
    delta = {k: d * clip_coef for k, d in delta.items()}
    # Add Gaussian noise
    for k in delta:
        noise = torch.randn_like(delta[k]) * (sigma * clip_norm)
        delta[k] = delta[k] + noise
    noised_state = {k: global_state[k] + delta[k] for k in delta}
    return noised_state


def run_experiment(
    clip_norm: float,
    train_ds: SmartBugsGraphDataset,
    test_ds: SmartBugsGraphDataset,
    class_weights: torch.Tensor,
    device: torch.device,
    global_init_state: dict,
) -> dict:
    model = DeepEvidenceGAT(node_feature_dim=33, num_classes=4, hidden_dim=128, num_heads=4, dropout=0.1)
    model.load_state_dict(global_init_state)
    model.to(device)
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_loader = make_graph_loader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = make_graph_loader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    criterion = FocalLoss(alpha=class_weights.to(device), gamma=2.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)

    best_acc = 0.0
    best_state = global_init_state

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, _ = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(logits, batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            optimizer.step()
        scheduler.step()

        # Apply DP noise to full model update at end of each epoch
        noised = clip_and_add_noise(model, global_state, clip_norm, SIGMA, device)
        model.load_state_dict(noised)
        global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Evaluate
        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                logits, _ = model(batch.x, batch.edge_index, batch.batch)
                preds.extend(logits.argmax(1).cpu().tolist())
                labels.extend(batch.y.cpu().tolist())
        acc = sum(p == l for p, l in zip(preds, labels)) / len(labels)
        if acc > best_acc:
            best_acc = acc
            best_state = global_state.copy()
            best_preds, best_labels = preds, labels

    f1 = f1_score(best_labels, best_preds, average="macro", zero_division=0)
    mcc = matthews_corrcoef(best_labels, best_preds)
    noise_std = SIGMA * clip_norm
    print(f"  clip_norm={clip_norm:.2f}: acc={best_acc:.4f} f1={f1:.4f} mcc={mcc:.4f}  noise_std={noise_std:.4f}")
    return {
        "clip_norm": clip_norm,
        "sigma": SIGMA,
        "noise_std": round(noise_std, 4),
        "accuracy": round(best_acc, 4),
        "f1_macro": round(f1, 4),
        "mcc": round(mcc, 4),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with open(MANIFEST_FILE) as f:
        all_entries = json.load(f)
    entries = [e for e in all_entries if e["parse_ok"]]
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(entries)).tolist()
    entries = [entries[i] for i in perm]
    n_test = max(1, int(0.2 * len(entries)))
    test_entries  = entries[:n_test]
    train_entries = entries[n_test:]

    # Oversample minority classes
    from scripts.train_centralized_gat import oversample_to_min, compute_class_weights
    train_entries = oversample_to_min(train_entries, min_count=300, seed=SEED)
    class_weights = compute_class_weights(train_entries)

    train_ds = SmartBugsGraphDataset(train_entries, preload=True)
    test_ds  = SmartBugsGraphDataset(test_entries,  preload=True)
    print(f"Train: {len(train_ds)}  Test: {len(test_ds)}")

    # Shared random init so experiments start from same point
    init_model = DeepEvidenceGAT(node_feature_dim=33, num_classes=4, hidden_dim=128, num_heads=4, dropout=0.1)
    torch.manual_seed(SEED)
    global_init_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}

    clip_norms = [0.1, 0.5, 1.0, 5.0]
    results = []
    for cn in clip_norms:
        print(f"\nRunning clip_norm={cn} ...")
        r = run_experiment(cn, train_ds, test_ds, class_weights, device, copy.deepcopy(global_init_state))
        results.append(r)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out}")
    print("\n=== DP Clipping Sweep Summary ===")
    print(f"{'clip_norm':>10} {'noise_std':>10} {'Acc':>8} {'F1':>8} {'MCC':>8}")
    for r in results:
        print(f"{r['clip_norm']:>10.2f} {r['noise_std']:>10.4f} {r['accuracy']:>8.4f} {r['f1_macro']:>8.4f} {r['mcc']:>8.4f}")


if __name__ == "__main__":
    main()
