"""E3 ablations and E4 graph baselines: standalone centralized trainer
(iotj_experiments/PROTOCOL.md §5). Same budget as the centralized FL condition:
5 epochs, batch 16, shuffled, fresh Adam(1e-3) per epoch, weighted CE with the fold's
N/(K*N_c) weights, grad clip 1.0, final-epoch model, CPU.

Usage: iotj_train_central.py --variant A0 --fold 0 --seed 20261124 [--threads 2]
"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from torch_geometric.loader import DataLoader  # noqa: E402
from torch_geometric.nn import (GCNConv, GINConv, SAGEConv, global_max_pool,  # noqa: E402
                                global_mean_pool)
from torch_geometric.utils import scatter  # noqa: E402
from src import graph_v3 as G  # noqa: E402
from src.fgat_v3_federated import V3ManifestDataset, build_function_gat_v3, read_manifest_v3  # noqa
from src.gat_model_v3 import RelationalGATLayer  # noqa: E402

VARIANTS = {
    "A0": "FunctionGATv3 full (reference)",
    "A1": "untyped edges (one relation)",
    "A2": "no attention (per-relation mean-aggregated linear messages, RGCN-style)",
    "A3": "no message passing (edges removed)",
    "A4": "2 layers",
    "A5": "no normalisation (GroupNorm -> identity)",
    "A6": "semantic feature groups zeroed (builtin, call_kind, writes, arith)",
    "A7": "syntax-only features (kind, field, depth)",
    "B1": "GCN 3x128",
    "B2": "GIN 3x128",
    "B3": "GraphSAGE 3x128",
}
LAYOUT = G.feature_layout()


def cols(groups):
    out = []
    for g in groups:
        o, n = LAYOUT[g]["offset"], len(LAYOUT[g]["values"]) if isinstance(LAYOUT[g].get("values"), list) else LAYOUT[g]["values"]
        out.extend(range(o, o + n))
    return out


SEMANTIC = cols(["builtin", "call_kind", "writes", "arith"])
SYNTAX_KEEP = set(cols(["kind", "field", "depth"]))
NON_SYNTAX = [i for i in range(G.FEATURE_DIM) if i not in SYNTAX_KEEP]


class Transformed(torch.utils.data.Dataset):
    def __init__(self, base, variant):
        self.base, self.v = base, variant

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        d = self.base[i]
        if self.v in ("A1", "B1", "B2", "B3"):
            d.edge_type = torch.zeros_like(d.edge_type)
        if self.v == "A3":
            d.edge_index = d.edge_index[:, :0]
            d.edge_type = d.edge_type[:0]
        if self.v == "A6":
            d.x[:, SEMANTIC] = 0
        if self.v == "A7":
            d.x[:, NON_SYNTAX] = 0
        return d


class MeanRelLayer(nn.Module):
    """sum_r mean_{j in N_r(i)} W_r h_j + root(h_i)  (RGCN-style, no attention)."""

    def __init__(self, channels, num_relations):
        super().__init__()
        self.rel = nn.ModuleList([nn.Linear(channels, channels, bias=False) for _ in range(num_relations)])
        self.root = nn.Linear(channels, channels)

    def forward(self, h, edge_index, edge_type):
        out = self.root(h)
        for r, lin in enumerate(self.rel):
            m = edge_type == r
            if bool(m.any()):
                src, dst = edge_index[0, m], edge_index[1, m]
                out = out + scatter(lin(h)[src], dst, dim=0, dim_size=h.size(0), reduce="mean")
        return out


class PlainGNN(nn.Module):
    def __init__(self, kind, fin, H=128, layers=3, dropout=0.2, k=4):
        super().__init__()
        self.inp = nn.Linear(fin, H)
        def conv():
            if kind == "B1":
                return GCNConv(H, H)
            if kind == "B2":
                return GINConv(nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, H)))
            return SAGEConv(H, H)
        self.convs = nn.ModuleList([conv() for _ in range(layers)])
        self.dropout = dropout
        self.head = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU(), nn.Dropout(dropout), nn.Linear(H, k))

    def forward(self, x, edge_index, edge_type, batch):
        h = F.relu(self.inp(x))
        for c in self.convs:
            h = F.dropout(F.relu(c(h, edge_index)), self.dropout, self.training) + h
        g = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], 1)
        return self.head(g), {}


def build(variant, base_cfg):
    cfg = json.loads(json.dumps(base_cfg))
    if variant in ("B1", "B2", "B3"):
        return PlainGNN(variant, G.FEATURE_DIM)
    if variant == "A1":
        from src.gat_model_v3 import FunctionGATv3
        mc = cfg["model"]
        return FunctionGATv3(node_feature_dim=mc["node_feature_dim"], num_relations=1, num_classes=4,
                             hidden_dim=mc["hidden_dim"], num_heads=mc["num_heads"], dropout=mc["dropout"],
                             num_layers=mc["num_layers"], norm=mc["norm"], norm_groups=mc["norm_groups"])
    if variant == "A4":
        cfg["model"]["num_layers"] = 2
    m = build_function_gat_v3(cfg)
    if variant == "A2":
        H, R = cfg["model"]["hidden_dim"], cfg["model"]["num_relations"]
        m.layers = nn.ModuleList([MeanRelLayer(H, R) for _ in m.layers])
    if variant == "A5":
        def strip(mod):
            for name, ch in mod.named_children():
                if isinstance(ch, nn.GroupNorm):
                    setattr(mod, name, nn.Identity())
                else:
                    strip(ch)
        strip(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out_dir = ROOT / "iotj_experiments/runs/central" / a.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{a.variant}_f{a.fold}_s{a.seed}"
    pred_path = ROOT / "iotj_experiments/results/predictions/central" / f"{tag}__test.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    if pred_path.exists():
        print("exists", pred_path)
        return 0
    cfg_path = ROOT / f"iotj_experiments/configs/cv/fold{a.fold}/s{a.seed}/centralized.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    sd = ROOT / cfg["dataset"]["split_dir"]
    train_doc, test_doc = read_manifest_v3(sd, "train"), read_manifest_v3(sd, "test")
    train = Transformed(V3ManifestDataset(train_doc["entries"]), a.variant)
    test = Transformed(V3ManifestDataset(test_doc["entries"]), a.variant)
    cw = torch.tensor(cfg["dataset"]["class_weights"], dtype=torch.float32)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    model = build(a.variant, cfg)
    crit = nn.CrossEntropyLoss(weight=cw)
    t0 = time.time()
    losses = []
    for ep in range(cfg["federated"]["rounds"]):
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=cfg["federated"]["learning_rate"])
        tot, nb = 0.0, 0
        for b in DataLoader(train, batch_size=cfg["federated"]["batch_size"], shuffle=True):
            opt.zero_grad()
            lg, _ = model(b.x, b.edge_index, b.edge_type, b.batch)
            loss = crit(lg, b.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); nb += 1
        losses.append(tot / nb)
    train_sec = time.time() - t0
    model.eval()
    rows = []
    with torch.no_grad():
        for e, b in zip(test_doc["entries"], DataLoader(test, batch_size=1, shuffle=False)):
            lg, _ = model(b.x, b.edge_index, b.edge_type, b.batch)
            lg = lg[0]
            rows.append({"function_id": e["function_id"], "label": e["label"],
                         "pred": int(torch.argmax(lg)), "probs": [round(float(p), 6) for p in torch.softmax(lg, 0)],
                         "family_id": e["family_id"], "unit": e["unit"], "isomorphic_input": e["isomorphic_input"]})
    torch.save(model.state_dict(), out_dir / f"{tag}.pt")
    meta = {"variant": a.variant, "description": VARIANTS[a.variant], "fold": a.fold, "seed": a.seed,
            "split_dir": cfg["dataset"]["split_dir"], "test_manifest_sha256": test_doc["manifest_sha256"],
            "train_manifest_sha256": train_doc["manifest_sha256"], "epoch_mean_losses": losses,
            "train_sec": round(train_sec, 1), "params": sum(p.numel() for p in model.parameters()),
            "n_train": len(train), "n_test": len(rows)}
    with open(pred_path, "w") as fh:
        fh.write(json.dumps({"_meta": meta}) + "\n")
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    acc = sum(r["pred"] == r["label"] for r in rows) / len(rows)
    print(json.dumps({**meta, "acc": round(acc, 4)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
