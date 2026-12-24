"""Bounded learnability diagnostic for FunctionGAT (Phase 2B, exploratory).

    env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B scripts/phase2b_learnability.py \
        --config phase2b/configs/learnability.yaml --out phase2b/learnability

Fresh FunctionGAT weights, CPU, plain centralised training on a small subset
of fgat_v2 train.json (val.json and test.json are never opened). No FL loop,
DP, SecAgg, attacks or chain backend. Each variant gets the same predeclared
step budget; the reference variant is run twice with the same seed.

Records per optimiser step: loss, pre-clip gradient norm, parameter-update
norm. At each checkpoint: eval-mode and batch-statistics (BN train-mode,
dropout off) loss, accuracy and confusion matrix on the training subset,
per-class mean logits, BatchNorm running-statistic ranges.

This shows whether the pipeline can fit labelled inputs. It says nothing about
generalisation: the subset is tiny, and evaluation is on the same graphs.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from torch_geometric.data import Batch  # noqa: E402

from src.gat_model import FunctionGAT  # noqa: E402
from src.hashing import hash_state_dict  # noqa: E402
from src.splits import graph_content_hash, load_split  # noqa: E402

NAMES = ["no_known_bug", "reentrancy", "arithmetic", "timestamp"]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def select_subset(cfg: dict) -> tuple[list[dict], dict]:
    """Label-blind random choice of distinct, verified inputs from train.json only."""
    sc = cfg["subset"]
    assert sc["manifest"] == "train"
    split_dir = ROOT / cfg["split_dir"]
    entries = load_split(split_dir, "train", verify=True)
    v2 = ROOT / "data" / "function_graphs_v2"
    funcs = {f["function_id"]: f for f in json.loads((v2 / "functions.json").read_text())}
    ledger = {r["function_id"]: r for r in json.loads((v2 / "label_ledger.json").read_text())}

    # Labels must not conflict for any model input anywhere in the ledger.
    iso = json.loads((v2 / "model_inputs.json").read_text())["functions"]
    labels_of = defaultdict(set)
    for fid, r in ledger.items():
        if r["label"] is not None:
            labels_of[iso[fid]["isomorphic_input"]].add(r["label"])

    rng = random.Random(sc["selection_seed"])
    by_class: dict[int, list[dict]] = defaultdict(list)
    seen = set()
    for e in sorted(entries, key=lambda e: e["function_id"]):
        if e["isomorphic_input"] in seen:
            continue
        if sc["exclude_truncated"] and funcs[e["function_id"]]["truncated"]:
            continue
        seen.add(e["isomorphic_input"])
        by_class[e["label"]].append(e)
    chosen = []
    for c in range(cfg["model"]["num_classes"]):
        pool = by_class[c][:]
        rng.shuffle(pool)
        if sc["one_per_family_first"]:
            first, rest, fams = [], [], set()
            for e in pool:
                (rest if e["family_id"] in fams else first).append(e)
                fams.add(e["family_id"])
            pool = first + rest
        chosen += pool[:sc["max_per_class"]]

    checks = Counter()
    for e in chosen:
        f, l = funcs[e["function_id"]], ledger[e["function_id"]]
        checks["ledger_label_matches"] += l["label"] == e["label"]
        checks["ledger_status_source_verified"] += l["status"] in ("positive", "negative")
        checks["source_sha256_matches_file"] += sha256_file(ROOT / f["path"]) == e["source_sha256"]
        checks["no_label_conflict_for_input"] += labels_of[e["isomorphic_input"]] == {e["label"]}
    checks["distinct_inputs"] = len({e["isomorphic_input"] for e in chosen})
    return chosen, {
        "eligible_distinct_inputs_by_class": {NAMES[c]: len(v) for c, v in sorted(by_class.items())},
        "chosen_by_class": {NAMES[c]: sum(e["label"] == c for e in chosen) for c in range(4)},
        "families": len({e["family_id"] for e in chosen}),
        "checks": dict(checks), "size": len(chosen),
        "train_manifest_sha256": json.loads((split_dir / "train.json").read_text())["manifest_sha256"],
        "function_ids": [e["function_id"] for e in chosen],
        "manifests_opened": ["train.json"],
    }


def load_graphs(entries: list[dict]) -> list:
    graphs = []
    for e in entries:
        d = torch.load(ROOT / e["graph_id"], weights_only=False)
        if graph_content_hash(d) != e["content_sha256"]:
            raise ValueError(f"{e['graph_id']}: content hash mismatch")
        stored = int(d.y.view(-1)[0])
        if stored != -1:
            raise ValueError(f"{e['graph_id']}: v2 graphs store y=-1, found {stored}")
        d.y = torch.tensor([e["label"]], dtype=torch.long)
        graphs.append(d)
    return graphs


def evaluate(model, graphs, criterion, batch_stats: bool) -> dict:
    """Full-subset pass. batch_stats: BN uses batch statistics, dropout stays off."""
    m = copy.deepcopy(model)
    m.eval()
    if batch_stats:
        for mod in m.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.train()
    b = Batch.from_data_list(graphs)
    with torch.no_grad():
        logits, _ = m(b.x, b.edge_index, b.batch)
        loss = float(criterion(logits, b.y))
    pred = logits.argmax(1)
    cm = np.zeros((4, 4), dtype=int)
    for t, p in zip(b.y.tolist(), pred.tolist()):
        cm[t, p] += 1
    return {"loss": loss, "accuracy": float((pred == b.y).float().mean()),
            "confusion": cm.tolist(),
            "mean_logits_by_true_class": {
                NAMES[c]: [round(v, 4) for v in logits[b.y == c].mean(0).tolist()]
                for c in range(4) if (b.y == c).any()},
            "logits_finite": bool(torch.isfinite(logits).all())}


def bn_stats(model) -> dict:
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            out[name] = {"mean_absmax": round(float(mod.running_mean.abs().max()), 4),
                         "var_min": round(float(mod.running_var.min()), 6),
                         "var_max": round(float(mod.running_var.max()), 4)}
    return out


def run_variant(name: str, cfg: dict, override: dict, graphs: list) -> dict:
    tc = {**cfg["training"], **{k: v for k, v in override.items() if k in cfg["training"]}}
    mc = {**cfg["model"], **{k: v for k, v in override.items() if k in cfg["model"]}}
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    model = FunctionGAT(node_feature_dim=mc["node_feature_dim"], num_classes=mc["num_classes"],
                        hidden_dim=mc["hidden_dim"], num_heads=mc["num_heads"],
                        dropout=mc["dropout"])
    init_hash = hash_state_dict(model.state_dict())
    labels = torch.tensor([int(g.y) for g in graphs])
    counts = torch.bincount(labels, minlength=mc["num_classes"]).double()
    if tc["class_weights"] == "balanced_subset":
        cw = (counts.sum() / (len(counts) * counts)).float()
    elif tc["class_weights"] is None:
        cw = None
    else:
        raise ValueError(tc["class_weights"])
    criterion = nn.CrossEntropyLoss(weight=cw)
    optim = torch.optim.Adam(model.parameters(), lr=tc["learning_rate"])

    steps, checkpoints = [], {}
    ckpts = set(tc["checkpoints"])
    first_grad = None

    def checkpoint(step):
        checkpoints[step] = {"eval_mode": evaluate(model, graphs, criterion, False),
                             "bn_batch_stats": evaluate(model, graphs, criterion, True),
                             "bn_running": bn_stats(model)}

    checkpoint(0)
    step, epoch, skipped = 0, 0, 0
    n, bs = len(graphs), tc["batch_size"]
    while step < tc["max_steps"]:
        order = torch.randperm(n, generator=gen).tolist()
        for i in range(0, n, bs):
            if step >= tc["max_steps"]:
                break
            idx = order[i:i + bs]
            if len(idx) < 2:            # graph-level BN cannot normalise one graph
                skipped += 1
                continue
            model.train()
            b = Batch.from_data_list([graphs[j] for j in idx])
            before = [p.detach().clone() for p in model.parameters()]
            optim.zero_grad()
            logits, _ = model(b.x, b.edge_index, b.batch)
            loss = criterion(logits, b.y)
            loss.backward()
            grads = [p.grad for p in model.parameters()]
            gnorm = float(torch.norm(torch.stack([g.norm() for g in grads if g is not None])))
            if first_grad is None:
                first_grad = {
                    pn: (None if p.grad is None else float(p.grad.norm()))
                    for pn, p in model.named_parameters()}
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=tc["grad_clip_norm"])
            optim.step()
            upd = float(torch.norm(torch.stack([(p.detach() - q).norm()
                                                for p, q in zip(model.parameters(), before)])))
            step += 1
            steps.append({"step": step, "epoch": epoch, "batch_size": len(idx),
                          "loss": float(loss), "grad_norm_preclip": gnorm, "update_norm": upd,
                          "batch_labels": Counter(b.y.tolist())})
            if step in ckpts:
                checkpoint(step)
        epoch += 1

    final = checkpoints[tc["max_steps"]]
    no_grad = [k for k, v in first_grad.items() if v is None or v == 0.0]
    crit = cfg["criteria"]
    verdict = {
        "loss_finite": all(math.isfinite(s["loss"]) for s in steps),
        "first_step_every_parameter_has_gradient": not no_grad,
        "final_eval_mode_train_accuracy": final["eval_mode"]["accuracy"],
        "meets_accuracy_criterion":
            final["eval_mode"]["accuracy"] >= crit["final_eval_mode_train_accuracy_min"],
    }
    return {
        "variant": name, "override": override, "model": mc,
        "training": {k: v for k, v in tc.items() if k != "checkpoints"},
        "class_weights": None if cw is None else [round(float(x), 6) for x in cw],
        "subset_class_counts": counts.int().tolist(),
        "init_state_sha256": init_hash,
        "final_state_sha256": hash_state_dict(model.state_dict()),
        "epochs_started": epoch, "skipped_singleton_batches": skipped,
        "parameters_without_gradient_at_step1": no_grad,
        "steps": [{**s, "batch_labels": dict(s["batch_labels"])} for s in steps],
        "checkpoints": {str(k): v for k, v in checkpoints.items()},
        "verdict": verdict,
    }


def plot(results: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, r in results.items():
        if name == "reference_repeat":
            continue
        xs = [s["step"] for s in r["steps"]]
        axes[0].plot(xs, [s["loss"] for s in r["steps"]], label=name, lw=1)
        ck = sorted(int(k) for k in r["checkpoints"])
        axes[1].plot(ck, [r["checkpoints"][str(k)]["eval_mode"]["accuracy"] for k in ck],
                     marker="o", ms=3, label=name)
    axes[0].set(xlabel="optimiser step", ylabel="mini-batch loss", yscale="log",
                title="Training loss (training subset)")
    axes[1].set(xlabel="optimiser step", ylabel="accuracy", ylim=(0, 1.02),
                title="Eval-mode accuracy on the SAME subset")
    axes[1].legend(fontsize=8)
    fig.suptitle("Phase 2B learnability diagnostic: exploratory, not generalisation", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="phase2b/configs/learnability.yaml")
    ap.add_argument("--out", default="phase2b/learnability")
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite")
    cfg_path = ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text())
    tc = cfg["training"]
    assert tc["device"] == "cpu"
    assert all(v.get("max_steps", tc["max_steps"]) <= 300 for v in cfg["variants"].values())
    torch.set_num_threads(tc["threads"])
    torch.use_deterministic_algorithms(tc["deterministic_algorithms"], warn_only=True)

    entries, subset_info = select_subset(cfg)
    graphs = load_graphs(entries)
    results = {name: run_variant(name, cfg, ov or {}, graphs)
               for name, ov in cfg["variants"].items()}

    ref, rep = results["reference"], results["reference_repeat"]
    repro = {
        "same_init_state": ref["init_state_sha256"] == rep["init_state_sha256"],
        "same_final_state": ref["final_state_sha256"] == rep["final_state_sha256"],
        "identical_loss_curve": [s["loss"] for s in ref["steps"]] == [s["loss"] for s in rep["steps"]],
        "identical_checkpoint_metrics": ref["checkpoints"] == rep["checkpoints"],
    }
    repro["bitwise_identical"] = all(repro.values())

    out.mkdir(parents=True)
    summary = {
        "status": "exploratory_non_confirmatory",
        "config": str(Path(args.config)), "config_sha256": sha256_file(cfg_path),
        "torch": torch.__version__, "threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "subset": subset_info,
        "repeated_training_reproducibility": repro,
        "variants": {n: {"verdict": r["verdict"], "class_weights": r["class_weights"],
                         "final_state_sha256": r["final_state_sha256"],
                         "loss_first": r["steps"][0]["loss"], "loss_last": r["steps"][-1]["loss"],
                         "grad_norm_first": r["steps"][0]["grad_norm_preclip"],
                         "grad_norm_last": r["steps"][-1]["grad_norm_preclip"],
                         "update_norm_first": r["steps"][0]["update_norm"],
                         "update_norm_last": r["steps"][-1]["update_norm"],
                         "steps": len(r["steps"]), "epochs": r["epochs_started"],
                         "final_eval_mode": r["checkpoints"][str(tc["max_steps"])]["eval_mode"],
                         "final_bn_batch_stats":
                             r["checkpoints"][str(tc["max_steps"])]["bn_batch_stats"]}
                     for n, r in results.items()},
        "caveat": "Training-subset fit only; no validation or test data was read. "
                  "Memorising a tiny subset is not evidence of generalisation.",
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(out / "runs.json", "w") as f:
        json.dump(results, f)
    plot(results, out / "loss_curves.png")
    print(json.dumps({k: summary[k] for k in ("subset", "repeated_training_reproducibility")},
                     indent=1))
    for n, v in summary["variants"].items():
        print(n, json.dumps(v["verdict"]), "loss", round(v["loss_first"], 4), "->",
              round(v["loss_last"], 4), "cm", v["final_eval_mode"]["confusion"])


if __name__ == "__main__":
    main()
