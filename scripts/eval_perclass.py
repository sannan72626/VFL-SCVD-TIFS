"""Per-class evaluation — reconstructs final global model from last-round
client checkpoints (FedAvg average) and reports per-class precision/recall/F1.

Usage:
    python scripts/eval_perclass.py --experiments iid noniid dp_s01 dp_s05 dp_s10 dp_s20 signflip20
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.gat_model import FunctionGAT
from src.graph_data import build_function_graph_federated_datasets, make_graph_loader

CLASS_NAMES = ["clean", "reentrancy", "integer_overflow", "timestamp_dependence"]

EXPERIMENT_MAP = {
    "iid":              ("fn_gat_slither_iid",             15),
    "noniid":           ("fn_gat_slither_noniid",          15),
    "dp_s01":           ("fn_gat_slither_dp_s01",          15),
    "dp_s05":           ("fn_gat_slither_dp_s05",          15),
    "dp_s10":           ("fn_gat_slither_dp_s10",          15),
    "dp_s20":           ("fn_gat_slither_dp_s20",          15),
    "signflip20":       ("fn_gat_slither_pc_signflip20",   15),
    "purechain":        ("fn_gat_slither_purechain",       10),
    "noniid_a01":       ("fn_gat_slither_noniid_a01",      15),
    "noniid_a03":       ("fn_gat_slither_noniid_a03",      15),
    "dp_s05_purechain": ("fn_gat_slither_dp_s05_purechain", 15),
}


def build_model():
    return FunctionGAT(
        node_feature_dim=41,
        hidden_dim=256,
        num_heads=8,
        num_classes=4,
        dropout=0.3,
    )


def load_global_state(artifact_dir: str, last_round: int, n_clients: int = 5) -> dict:
    """Load final global state — prefer the exact state saved by fl_loop."""
    saved = os.path.join(artifact_dir, "global_model_final.pt")
    if os.path.exists(saved):
        print(f"  [info] loading global_model_final.pt (exact training state)")
        return torch.load(saved, map_location="cpu")

    # Fallback: equal-weight average of last-round client checkpoints.
    print(f"  [warn] global_model_final.pt not found — reconstructing from client ckpts")
    states = []
    for c in range(n_clients):
        path = os.path.join(artifact_dir, f"round{last_round:03d}_client_{c:02d}.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing: {path}")
        states.append(torch.load(path, map_location="cpu"))

    avg = {}
    for key in states[0]:
        stacked = torch.stack([s[key].float() for s in states])
        avg[key] = stacked.mean(dim=0)
    return avg


def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits, _ = model(batch.x, batch.edge_index, batch.batch)
            y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
            y_true.extend(batch.y.cpu().tolist())
    return y_true, y_pred


def run_experiment(name: str, exp_dir: str, last_round: int, device):
    artifact_dir = os.path.join(exp_dir, "results", "artifacts")
    print(f"\n{'='*60}")
    print(f"  {name}  (last_round={last_round})")
    print(f"{'='*60}")

    global_state = load_global_state(artifact_dir, last_round)

    model = build_model().to(device)
    # Load with strict=False to handle BN buffers that may differ
    missing, unexpected = model.load_state_dict(global_state, strict=False)
    if missing:
        print(f"  [warn] missing keys: {missing[:3]}...")
    model.eval()

    _, test_dataset = build_function_graph_federated_datasets(
        num_clients=5, split="iid", seed=42, alpha=0.5
    )
    test_loader = make_graph_loader(test_dataset, batch_size=64, shuffle=False)

    y_true, y_pred = evaluate(model, test_loader, device)

    report = classification_report(
        y_true, y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)

    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
    print("Confusion matrix:")
    print(cm)

    return {
        "experiment": name,
        "last_round": last_round,
        "per_class": {
            cls: {
                "precision": round(report[cls]["precision"], 4),
                "recall":    round(report[cls]["recall"],    4),
                "f1":        round(report[cls]["f1-score"],  4),
                "support":   int(report[cls]["support"]),
            }
            for cls in CLASS_NAMES
        },
        "macro_avg": {
            "precision": round(report["macro avg"]["precision"], 4),
            "recall":    round(report["macro avg"]["recall"],    4),
            "f1":        round(report["macro avg"]["f1-score"],  4),
        },
        "accuracy": round(report["accuracy"], 4),
        "confusion_matrix": cm.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+", default=list(EXPERIMENT_MAP.keys()))
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--out", default="outputs/per_class_results.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    results = []
    for key in args.experiments:
        if key not in EXPERIMENT_MAP:
            print(f"Unknown experiment: {key}, skipping")
            continue
        exp_name, last_round = EXPERIMENT_MAP[key]
        exp_dir = os.path.join(args.outputs_root, exp_name)
        if not os.path.isdir(exp_dir):
            print(f"Directory not found: {exp_dir}, skipping")
            continue
        try:
            r = run_experiment(exp_name, exp_dir, last_round, device)
            results.append(r)
        except Exception as e:
            print(f"  ERROR: {e}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)
    print(f"\nSaved to {args.out}")

    # Print summary table
    print("\n" + "="*80)
    print(f"  {'Experiment':<28} {'Clean':>8} {'Reent':>8} {'IntOvf':>8} {'Timestamp':>10}")
    print(f"  {'':28} {'F1':>8} {'F1':>8} {'F1':>8} {'F1':>10}")
    print("="*80)
    for r in results:
        pc = r["per_class"]
        print(f"  {r['experiment']:<28} "
              f"{pc['clean']['f1']:>8.4f} "
              f"{pc['reentrancy']['f1']:>8.4f} "
              f"{pc['integer_overflow']['f1']:>8.4f} "
              f"{pc['timestamp_dependence']['f1']:>10.4f}")
    print("="*80)


if __name__ == "__main__":
    main()
