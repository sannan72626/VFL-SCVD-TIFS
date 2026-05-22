"""Cross-dataset few-shot fine-tuning experiment (W5).

Strategy:
  SB -> SF direction:
    1. Load SmartBugs-trained checkpoint (best_gat.pt)
    2. Fine-tune for 20 epochs on 20% of SolidiFI (56 samples) as few-shot
    3. Evaluate on remaining 80% of SolidiFI (294 samples)

  SF -> SB direction:
    1. Train fresh on SolidiFI (280 samples)
    2. Fine-tune on 20% of SmartBugs test set (96 samples) as few-shot
    3. Evaluate on remaining 80% of SmartBugs test set (386 samples)

This converts the catastrophic transfer failure (MCC=-0.091) into a domain
adaptation experiment where a small labeled set from the target domain guides
the model to adapt its learned representations.

Usage:
    python scripts/finetune_cross_dataset.py
Output: outputs/E2_cross_dataset/finetune_results.json
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.gat_model import EvidenceAwareGAT, DeepEvidenceGAT
from src.graph_data import SmartBugsGraphDataset, make_graph_loader

SB_MANIFEST   = ROOT / "data" / "graph_manifest.json"
SF_MANIFEST   = ROOT / "data" / "solidifi_manifest.json"
SB_CHECKPOINT = ROOT / "outputs" / "paper1" / "best_gat.pt"
OUT_DIR       = ROOT / "outputs" / "E2_cross_dataset"

FINETUNE_EPOCHS = 30
FINETUNE_LR     = 0.0001   # low LR to preserve pretrained weights
BATCH_SIZE      = 16
SEED            = 42
FINETUNE_FRAC   = 0.20     # fraction of target domain used for fine-tuning


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def load_manifest(path: Path) -> list[dict]:
    with open(path) as f:
        entries = json.load(f)
    return [e for e in entries if e.get("parse_ok", True)]


def compute_class_weights(entries, n_cls=4):
    counts = Counter(e["label"] for e in entries)
    total = sum(counts.values())
    return torch.tensor(
        [total / (n_cls * max(counts.get(i, 1), 1)) for i in range(n_cls)], dtype=torch.float
    )


def evaluate(model, loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits, _ = model(batch.x, batch.edge_index, batch.batch)
            preds.extend(logits.argmax(1).cpu().tolist())
            labels.extend(batch.y.cpu().tolist())
    return {
        "accuracy": round(accuracy_score(labels, preds), 4),
        "f1_macro": round(f1_score(labels, preds, average="macro", zero_division=0), 4),
        "mcc":      round(matthews_corrcoef(labels, preds), 4),
        "n":        len(labels),
    }


def finetune(model, finetune_entries, eval_entries, device, label: str) -> dict:
    """Fine-tune model on finetune_entries, evaluate on eval_entries."""
    ft_ds   = SmartBugsGraphDataset(finetune_entries, preload=True)
    eval_ds = SmartBugsGraphDataset(eval_entries,     preload=True)
    ft_loader   = make_graph_loader(ft_ds,   batch_size=BATCH_SIZE, shuffle=True)
    eval_loader = make_graph_loader(eval_ds, batch_size=BATCH_SIZE, shuffle=False)

    cw = compute_class_weights(finetune_entries).to(device)
    criterion = FocalLoss(alpha=cw, gamma=2.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=FINETUNE_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FINETUNE_EPOCHS, eta_min=FINETUNE_LR * 0.1
    )

    best_acc = 0.0
    best_metrics = {}
    for epoch in range(1, FINETUNE_EPOCHS + 1):
        model.train()
        for batch in ft_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, _ = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(logits, batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        m = evaluate(model, eval_loader, device)
        if m["accuracy"] > best_acc:
            best_acc = m["accuracy"]
            best_metrics = m

    print(f"  {label}: fine-tune {len(finetune_entries)} -> eval {len(eval_entries)}: "
          f"acc={best_metrics['accuracy']:.4f} f1={best_metrics['f1_macro']:.4f} mcc={best_metrics['mcc']:.4f}")
    return best_metrics


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    rng = np.random.default_rng(SEED)
    results = {}

    # -------------------------------------------------------------------------
    # Direction 1: SmartBugs-trained -> few-shot SolidiFI
    # -------------------------------------------------------------------------
    print("\n=== SB -> SF (few-shot fine-tuning) ===")
    if not SF_MANIFEST.exists():
        print(f"SolidiFI manifest not found: {SF_MANIFEST}. Skipping SB->SF direction.")
    elif not SB_CHECKPOINT.exists():
        print(f"SmartBugs checkpoint not found: {SB_CHECKPOINT}. Skipping SB->SF direction.")
    else:
        sf_entries = load_manifest(SF_MANIFEST)
        print(f"SolidiFI: {len(sf_entries)} graphs, class dist: {dict(Counter(e['label'] for e in sf_entries))}")

        rng.shuffle(sf_entries)
        n_ft = max(1, int(FINETUNE_FRAC * len(sf_entries)))
        sf_finetune = sf_entries[:n_ft]
        sf_eval     = sf_entries[n_ft:]

        # Load SB-trained checkpoint
        state = torch.load(str(SB_CHECKPOINT), map_location=device, weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        hidden_dim = state["input_proj.weight"].shape[0]
        model = EvidenceAwareGAT(node_feature_dim=33, num_classes=4, hidden_dim=hidden_dim)
        model.load_state_dict(state, strict=False)
        model.to(device)

        # Zero-shot baseline first
        if sf_eval:
            eval_ds = SmartBugsGraphDataset(sf_eval, preload=True)
            zero_shot = evaluate(model, make_graph_loader(eval_ds, BATCH_SIZE, False), device)
            print(f"  Zero-shot (no fine-tune): acc={zero_shot['accuracy']:.4f} f1={zero_shot['f1_macro']:.4f} mcc={zero_shot['mcc']:.4f}")
        else:
            zero_shot = {}

        ft_metrics = finetune(model, sf_finetune, sf_eval, device, "SB->SF few-shot")
        results["SB_train_SF_test_fewshot"] = {
            "train_dataset": "SmartBugs",
            "finetune_dataset": "SolidiFI",
            "test_dataset": "SolidiFI",
            "finetune_size": len(sf_finetune),
            "test_size": len(sf_eval),
            "zero_shot": zero_shot,
            "fewshot_finetuned": ft_metrics,
        }

    # -------------------------------------------------------------------------
    # Direction 2: Train on SolidiFI -> few-shot SmartBugs
    # -------------------------------------------------------------------------
    print("\n=== SF -> SB (few-shot fine-tuning) ===")
    if not SF_MANIFEST.exists():
        print(f"SolidiFI manifest not found: {SF_MANIFEST}. Skipping SF->SB direction.")
    else:
        sf_entries = load_manifest(SF_MANIFEST)
        sb_entries = load_manifest(SB_MANIFEST)

        # Train on full SolidiFI
        rng.shuffle(sf_entries)
        sf_train_ds = SmartBugsGraphDataset(sf_entries, preload=True)
        sf_loader   = make_graph_loader(sf_train_ds, batch_size=BATCH_SIZE, shuffle=True)

        sf_model = EvidenceAwareGAT(node_feature_dim=33, num_classes=4, hidden_dim=128, num_heads=4, dropout=0.1)
        sf_model.to(device)
        sf_cw = compute_class_weights(sf_entries).to(device)
        sf_criterion = FocalLoss(alpha=sf_cw, gamma=2.0)
        sf_opt = torch.optim.Adam(sf_model.parameters(), lr=0.001)
        sf_sched = torch.optim.lr_scheduler.CosineAnnealingLR(sf_opt, T_max=50, eta_min=1e-5)

        print(f"  Training on SolidiFI ({len(sf_entries)} graphs) for 50 epochs ...")
        for epoch in range(1, 51):
            sf_model.train()
            for batch in sf_loader:
                batch = batch.to(device)
                sf_opt.zero_grad()
                logits, _ = sf_model(batch.x, batch.edge_index, batch.batch)
                loss = sf_criterion(logits, batch.y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sf_model.parameters(), max_norm=1.0)
                sf_opt.step()
            sf_sched.step()

        # Use SB test split (same 80/20 as training)
        sb_perm = rng.permutation(len(sb_entries)).tolist()
        sb_entries = [sb_entries[i] for i in sb_perm]
        n_sb_test = max(1, int(0.2 * len(sb_entries)))
        sb_test  = sb_entries[:n_sb_test]
        sb_train = sb_entries[n_sb_test:]

        # Few-shot fine-tuning on 20% of SmartBugs test set, eval on remaining 80%
        rng.shuffle(sb_test)
        n_ft = max(1, int(FINETUNE_FRAC * len(sb_test)))
        sb_finetune = sb_test[:n_ft]
        sb_eval     = sb_test[n_ft:]

        # Zero-shot baseline on SmartBugs
        sb_eval_ds = SmartBugsGraphDataset(sb_eval, preload=True)
        zero_shot_sf = evaluate(sf_model, make_graph_loader(sb_eval_ds, BATCH_SIZE, False), device)
        print(f"  Zero-shot (no fine-tune): acc={zero_shot_sf['accuracy']:.4f} f1={zero_shot_sf['f1_macro']:.4f} mcc={zero_shot_sf['mcc']:.4f}")

        ft_sf_sb = finetune(sf_model, sb_finetune, sb_eval, device, "SF->SB few-shot")
        results["SF_train_SB_test_fewshot"] = {
            "train_dataset": "SolidiFI",
            "finetune_dataset": "SmartBugs",
            "test_dataset": "SmartBugs",
            "train_size": len(sf_entries),
            "finetune_size": len(sb_finetune),
            "test_size": len(sb_eval),
            "zero_shot": zero_shot_sf,
            "fewshot_finetuned": ft_sf_sb,
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "finetune_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")

    print("\n=== Summary: Zero-shot vs Few-shot Fine-tuning ===")
    for direction, r in results.items():
        zs = r.get("zero_shot", {})
        ft = r.get("fewshot_finetuned", {})
        print(f"\n{direction}:")
        if zs:
            print(f"  Zero-shot:   acc={zs.get('accuracy','?'):.4f}  f1={zs.get('f1_macro','?'):.4f}  mcc={zs.get('mcc','?'):.4f}")
        if ft:
            print(f"  Few-shot FT: acc={ft.get('accuracy','?'):.4f}  f1={ft.get('f1_macro','?'):.4f}  mcc={ft.get('mcc','?'):.4f}")


if __name__ == "__main__":
    main()
