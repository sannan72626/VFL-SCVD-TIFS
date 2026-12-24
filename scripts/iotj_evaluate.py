"""Score final-stage checkpoints of iotj runs (iotj_experiments/PROTOCOL.md §3).

For each run directory: load results/artifacts/global_model_final_stage.pt through
load_run_checkpoint_v3 (sidecar, file hash, architecture identity, state digests), then
predict every entry of the named manifest(s) one graph at a time in eval mode under
torch.no_grad; prediction = argmax of the logits. Writes one JSONL per run and split.

Usage: iotj_evaluate.py <out_dir> <run_dir> [<run_dir> ...] [--splits test] [--split-dir D]
  split dir defaults to the run's config dataset.split_dir. fltrust_root is never opened.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import torch
import yaml
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from torch_geometric.loader import DataLoader  # noqa: E402
from src.fgat_v3_federated import (V3ManifestDataset, load_run_checkpoint_v3,  # noqa: E402
                                   read_manifest_v3)
from src.model import build_model_from_config  # noqa: E402
from src.model_dispatch import graph_forward  # noqa: E402

_DS_CACHE: dict = {}


def dataset(split_dir: str, name: str):
    assert name != "fltrust_root"
    key = (split_dir, name)
    if key not in _DS_CACHE:
        doc = read_manifest_v3(ROOT / split_dir, name)
        _DS_CACHE[key] = (doc, V3ManifestDataset(doc["entries"]))
    return _DS_CACHE[key]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--splits", default="test")
    ap.add_argument("--split-dir", default=None)
    a = ap.parse_args()
    torch.set_num_threads(4)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for run in a.runs:
        run = Path(run)
        cfg = yaml.safe_load((run / "config_used.yaml").read_text())
        ckpt = run / "results/artifacts/global_model_final_stage.pt"
        model, side = load_run_checkpoint_v3(ckpt, lambda: build_model_from_config(cfg))
        model.eval()
        sd = a.split_dir or cfg["dataset"]["split_dir"]
        for name in a.splits.split(","):
            dest = out / f"{cfg['experiment_name']}__{name}.jsonl"
            if dest.exists():
                print("exists", dest)
                continue
            doc, ds = dataset(sd, name)
            rows = []
            with torch.no_grad():
                for e, batch in zip(doc["entries"], DataLoader(ds, batch_size=1, shuffle=False)):
                    assert batch.function_id[0] == e["function_id"]
                    lg, _ = graph_forward(model, batch)
                    lg = lg[0]
                    rows.append({"function_id": e["function_id"], "label": e["label"],
                                 "pred": int(torch.argmax(lg).item()),
                                 "probs": [round(float(p), 6) for p in torch.softmax(lg, 0)],
                                 "family_id": e["family_id"], "unit": e["unit"],
                                 "isomorphic_input": e["isomorphic_input"]})
            meta = {"run": str(run), "experiment_name": cfg["experiment_name"], "seed": cfg["seed"],
                    "split_dir": sd, "split": name, "manifest_sha256": doc["manifest_sha256"],
                    "checkpoint_sha256": side["checkpoint_sha256"],
                    "model_state_sha256": side["model_state_sha256"], "n": len(rows)}
            with open(dest, "w") as fh:
                fh.write(json.dumps({"_meta": meta}) + "\n")
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            acc = sum(r["pred"] == r["label"] for r in rows) / len(rows)
            print(cfg["experiment_name"], name, len(rows), f"acc={acc:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
