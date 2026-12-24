"""FunctionGATv3 x fgat_v3 loader/forward/backward smoke test on CPU (Phase 2E).

    env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B scripts/phase2e_integration_smoke.py \
        --scratch <scratchpad dir>

Training split only: data/splits/fgat_v3/train.json is the one manifest opened.
A stratified subset of distinct inputs is loaded through src/dataset_v3.py
load_manifest (hash-verified), a GroupNorm FunctionGATv3 consumes x, edge_index
and edge_type, and a few optimiser steps are taken twice from the same seed.
Nothing is evaluated on validation or test data and no accuracy is reported:
losses are recorded only to show that they are finite and that gradients flow.

Also checked: batch independence, identity stability, checkpoint save/load into
--scratch only, and refusal of historical checkpoints under outputs/ (read-only).
Writes phase2e/integration_smoke.json (refuses to overwrite).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import dataset_v3 as D  # noqa: E402
from src import graph_v3 as G  # noqa: E402
from src.gat_model_v3 import FunctionGATv3, load_checkpoint, save_checkpoint  # noqa: E402

SPLIT_DIR = ROOT / "data/splits/fgat_v3"
OUT = ROOT / "phase2e/integration_smoke.json"
CODE = ("src/graph_v3.py", "src/gat_model_v3.py", "src/dataset_v3.py",
        "scripts/phase2e_integration_smoke.py")


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def state_sha256(model) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def check_compatible(model, doc: dict, sample) -> None:
    ident = model.identity()
    if ident["representation"] != doc["representation"]:
        raise ValueError(f"model expects {ident['representation']}, manifest is {doc['representation']}")
    if ident["node_feature_dim"] != sample.x.shape[1] or ident["num_relations"] != G.NUM_RELATIONS:
        raise ValueError("model feature/relation dimensions do not match fgat-v3.0")


def subset(doc: dict, per_class: int, seed: int) -> list[dict]:
    """Up to per_class distinct isomorphic inputs per class, one row each."""
    by = defaultdict(dict)
    for e in sorted(doc["entries"], key=lambda e: e["function_id"]):
        by[e["label"]].setdefault(e["isomorphic_input"], e)
    rng = random.Random(seed)
    out = []
    for c in sorted(by):
        reps = list(by[c].values())
        rng.shuffle(reps)
        out += reps[:per_class]
    return sorted(out, key=lambda e: e["function_id"])


def train_once(graphs, args) -> dict:
    from torch_geometric.loader import DataLoader
    seed_all(args.seed)
    model = FunctionGATv3(G.FEATURE_DIM, G.NUM_RELATIONS)          # defaults: GroupNorm
    init = state_sha256(model)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(graphs, batch_size=args.batch_size, shuffle=True, generator=gen)
    steps, no_grad_step1, it = [], None, iter(loader)
    model.train()
    for step in range(1, args.steps + 1):
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader)
            b = next(it)
        opt.zero_grad()
        logits, _ = model(b.x, b.edge_index, b.edge_type, b.batch)
        loss = F.cross_entropy(logits, b.y)
        loss.backward()
        if step == 1:
            no_grad_step1 = sorted(n for n, p in model.named_parameters()
                                   if p.grad is None or not bool(p.grad.abs().sum()))
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")))
        opt.step()
        steps.append({"step": step, "graphs": int(b.num_graphs), "loss": float(loss),
                      "grad_norm": gnorm, "relations_in_batch": sorted(set(b.edge_type.tolist()))})
    return {"model": model, "init_state_sha256": init, "final_state_sha256": state_sha256(model),
            "steps": steps, "params_without_gradient_step1": no_grad_step1}


def batch_independence(model, graphs) -> float:
    from torch_geometric.data import Batch
    model.eval()
    with torch.no_grad():
        b = Batch.from_data_list(graphs)
        full = model(b.x, b.edge_index, b.edge_type, b.batch)[0]
        diff = 0.0
        for i, g in enumerate(graphs):
            a = Batch.from_data_list([g])
            diff = max(diff, float((model(a.x, a.edge_index, a.edge_type, a.batch)[0][0]
                                    - full[i]).abs().max()))
    return diff


def historical_refusals(model, limit_fedprox: int) -> list[dict]:
    paper = sorted((ROOT / "outputs").glob("paper1*/*.pt"))
    fed = sorted((ROOT / "outputs").glob("*/results/artifacts/*.pt"))[:limit_fedprox]
    out = []
    for p in paper + fed:
        before = sha256(p)
        try:
            load_checkpoint(model, p)
            outcome, msg = "LOADED", ""
        except Exception as ex:                                    # noqa: BLE001
            outcome, msg = f"refused:{type(ex).__name__}", str(ex).splitlines()[0][:200]
        out.append({"path": str(p.relative_to(ROOT)), "sha256": before,
                    "unchanged_after": sha256(p) == before, "outcome": outcome, "message": msg})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True, help="directory for the smoke checkpoint")
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20261024)
    ap.add_argument("--fedprox-checkpoints", type=int, default=3)
    args = ap.parse_args()
    scratch = Path(args.scratch).resolve()
    if ROOT in scratch.parents or scratch == ROOT:
        sys.exit("--scratch must be outside the repository")
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t0 = time.time()

    sums = dict(line.split()[::-1] for line in (SPLIT_DIR / "SHA256SUMS").read_text().splitlines())
    train_path = SPLIT_DIR / "train.json"
    if sha256(train_path) != sums["train.json"]:
        sys.exit("train.json does not match SHA256SUMS")
    doc = json.loads(train_path.read_text())
    chosen = subset(doc, args.per_class, args.seed)
    sub_manifest = scratch / "smoke_train_subset.json"
    sub_doc = {**{k: v for k, v in doc.items() if k != "entries"}, "entries": chosen,
               "manifest_sha256": D.manifest_sha256(chosen), "subset_of": doc["manifest_sha256"]}
    scratch.mkdir(parents=True, exist_ok=True)
    sub_manifest.write_text(json.dumps(sub_doc))
    graphs = D.load_manifest(sub_manifest)                          # hash-verified per graph
    full_load_ok = len(D.load_manifest(train_path)) == doc["num_graphs"]

    r1 = train_once(graphs, args)
    r2 = train_once(graphs, args)
    model = r1["model"]
    check_compatible(model, doc, graphs[0])
    bi = batch_independence(model, graphs)

    gn = FunctionGATv3(G.FEATURE_DIM, G.NUM_RELATIONS).identity()["identity_sha256"]
    identity = {
        "same_config_same_sha": gn == FunctionGATv3(G.FEATURE_DIM, G.NUM_RELATIONS).identity()["identity_sha256"],
        "trained_model_sha_equals_fresh": gn == model.identity()["identity_sha256"],
        "batchnorm_differs": gn != FunctionGATv3(G.FEATURE_DIM, G.NUM_RELATIONS, norm="batchnorm").identity()["identity_sha256"],
        "hidden_dim_differs": gn != FunctionGATv3(G.FEATURE_DIM, G.NUM_RELATIONS, hidden_dim=64).identity()["identity_sha256"],
        "v2_feature_dim_differs": gn != FunctionGATv3(41, G.NUM_RELATIONS).identity()["identity_sha256"],
    }
    try:
        check_compatible(FunctionGATv3(41, G.NUM_RELATIONS, representation="fgat-v2"), doc, graphs[0])
        identity["v2_model_refused_for_v3_manifest"] = False
    except ValueError:
        identity["v2_model_refused_for_v3_manifest"] = True

    ckpt = scratch / f"smoke_functiongatv3_{int(time.time())}.pt"
    save_checkpoint(model, ckpt, extra={"phase": "2E smoke", "train_manifest": doc["manifest_sha256"]})
    ck = {"path_outside_repo": ROOT not in ckpt.resolve().parents, "sha256": sha256(ckpt)}
    try:
        save_checkpoint(model, ckpt)
        ck["overwrite_refused"] = False
    except FileExistsError:
        ck["overwrite_refused"] = True
    reloaded = FunctionGATv3(G.FEATURE_DIM, G.NUM_RELATIONS)
    ck["extra"] = load_checkpoint(reloaded, ckpt)
    ck["reloaded_state_identical"] = state_sha256(reloaded) == r1["final_state_sha256"]
    try:
        load_checkpoint(FunctionGATv3(G.FEATURE_DIM, G.NUM_RELATIONS, norm="batchnorm"), ckpt)
        ck["batchnorm_model_refused"] = False
    except ValueError:
        ck["batchnorm_model_refused"] = True

    hist = historical_refusals(FunctionGATv3(G.FEATURE_DIM, G.NUM_RELATIONS), args.fedprox_checkpoints)

    def head():
        try:
            return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        except Exception:                                           # noqa: BLE001
            return "unknown"

    import torch_geometric
    report = {
        "status": "smoke_test_only_non_confirmatory",
        "generated_by": "scripts/phase2e_integration_smoke.py", "args": vars(args),
        "git_head": head(),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "torch_geometric": torch_geometric.__version__, "numpy": np.__version__,
                        "device": "cpu", "threads": torch.get_num_threads(),
                        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()},
        "code_sha256": {c: sha256(ROOT / c) for c in CODE},
        "data": {"manifests_opened": ["data/splits/fgat_v3/train.json"],
                 "train_manifest_sha256": doc["manifest_sha256"],
                 "train_file_sha256": sums["train.json"],
                 "split_sha256sums_sha256": sha256(SPLIT_DIR / "SHA256SUMS"),
                 "full_train_manifest_loaded_and_verified": full_load_ok,
                 "full_train_graphs": doc["num_graphs"],
                 "subset_size": len(chosen),
                 "subset_by_class": {str(c): sum(e["label"] == c for e in chosen) for c in range(4)},
                 "subset_distinct_inputs": len({e["isomorphic_input"] for e in chosen}),
                 "subset_manifest_sha256": sub_doc["manifest_sha256"],
                 "subset_function_ids": [e["function_id"] for e in chosen],
                 "input_tensors": {"x": [int(graphs[0].x.shape[1])], "edge_type_range":
                                   [int(min(g.edge_type.min() for g in graphs)),
                                    int(max(g.edge_type.max() for g in graphs))]}},
        "architecture": {"identity": model.identity(),
                         "parameters": sum(p.numel() for p in model.parameters())},
        "training": {"optimizer": "Adam", "lr": args.lr, "loss": "cross_entropy (unweighted)",
                     "steps": r1["steps"],
                     "all_losses_finite": all(np.isfinite(s["loss"]) for s in r1["steps"]),
                     "params_without_gradient_step1": r1["params_without_gradient_step1"],
                     "init_state_sha256": r1["init_state_sha256"],
                     "final_state_sha256": r1["final_state_sha256"],
                     "repeat_bitwise_identical": (r1["final_state_sha256"] == r2["final_state_sha256"]
                                                  and [s["loss"] for s in r1["steps"]]
                                                  == [s["loss"] for s in r2["steps"]])},
        "batch_independence_max_abs_logit_diff": bi,
        "identity": identity,
        "checkpoint": ck,
        "historical_checkpoints": {"checked": len(hist),
                                   "all_refused": all(h["outcome"] != "LOADED" for h in hist),
                                   "all_unchanged": all(h["unchanged_after"] for h in hist),
                                   "rows": hist},
        "not_done": ["no validation or test manifest opened", "no accuracy or F1 computed",
                     "no multi-seed training", "no DP accounting", "FLTrust/SecAgg not enabled",
                     "no blockchain transaction"],
        "seconds": round(time.time() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "x") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: report[k] for k in ("data", "batch_independence_max_abs_logit_diff",
                                             "identity", "checkpoint")}, indent=1, default=str)[:4000])
    print(json.dumps({"losses": [round(s["loss"], 4) for s in r1["steps"]],
                      "repeat_identical": report["training"]["repeat_bitwise_identical"],
                      "no_grad_step1": len(r1["params_without_gradient_step1"]),
                      "historical": {h["path"]: h["outcome"] for h in hist}}, indent=1))


if __name__ == "__main__":
    main()
