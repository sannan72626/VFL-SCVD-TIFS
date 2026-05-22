"""Evaluate the FL global model split by data source (SmartBugs vs SolidiFI).

Loads the saved global_model_final.pt from an experiment and evaluates separately
on the SmartBugs-origin and SolidiFI-origin entries in the test set.

Usage:
    python scripts/eval_per_source.py --experiment fn_gat_slither_iid
"""
import argparse, json, os, sys
import torch
from sklearn.metrics import classification_report

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.gat_model import FunctionGAT
from src.graph_data import SmartBugsGraphDataset, make_graph_loader
import numpy as np

MANIFEST = "data/function_manifest_slither.json"
CLASS_NAMES = ["clean", "reentrancy", "integer_overflow", "timestamp_dependence"]


def build_model():
    return FunctionGAT(node_feature_dim=41, hidden_dim=256, num_heads=8, num_classes=4, dropout=0.3)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="fn_gat_slither_iid")
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifact_dir = os.path.join(args.outputs_root, args.experiment, "results", "artifacts")
    model_path = os.path.join(artifact_dir, "global_model_final.pt")

    if not os.path.exists(model_path):
        print(f"ERROR: {model_path} not found")
        sys.exit(1)

    model = build_model().to(device)
    state = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state, strict=False)
    model.eval()

    # Load and split manifest by source
    with open(MANIFEST) as f:
        all_entries = [e for e in json.load(f) if e.get("parse_ok", True)]

    rng = np.random.default_rng(args.seed)
    idx_perm = rng.permutation(len(all_entries)).tolist()
    entries = [all_entries[i] for i in idx_perm]
    n_test = max(1, int(0.15 * len(entries)))
    test_entries = entries[:n_test]

    solidifi_entries = [e for e in test_entries if "solidifi" in e.get("contract_stem", "").lower()]
    smartbugs_entries = [e for e in test_entries if "solidifi" not in e.get("contract_stem", "").lower()]

    print(f"\nExperiment: {args.experiment}")
    print(f"Total test: {len(test_entries)} | SmartBugs: {len(smartbugs_entries)} | SolidiFI: {len(solidifi_entries)}")

    results = {}
    for source_name, source_entries in [("SolidiFI", solidifi_entries), ("SmartBugs", smartbugs_entries)]:
        if len(source_entries) < 5:
            print(f"\n{source_name}: only {len(source_entries)} samples — skipping")
            continue
        loader = make_graph_loader(SmartBugsGraphDataset(source_entries), batch_size=64, shuffle=False)
        y_true, y_pred = evaluate(model, loader, device)
        report = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                       output_dict=True, zero_division=0)
        print(f"\n{'='*50}")
        print(f"  {source_name} subset  (n={len(source_entries)})")
        print(f"{'='*50}")
        print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
        results[source_name] = {
            "n": len(source_entries),
            "accuracy": round(report["accuracy"], 4),
            "f1_macro": round(report["macro avg"]["f1-score"], 4),
            "per_class": {cls: {"f1": round(report[cls]["f1-score"], 4),
                                "precision": round(report[cls]["precision"], 4),
                                "recall": round(report[cls]["recall"], 4)}
                          for cls in CLASS_NAMES},
        }

    out_path = os.path.join(args.outputs_root, f"{args.experiment}_per_source.json")
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
