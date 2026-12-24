"""Learnability and consistency diagnostic for FunctionGATv3 on fgat-v3 inputs (Phase 2D).

    env -u PURECHAIN_PRIVATE_KEY PYTHONPATH=<tree-sitter overlay> \
        .venv/bin/python -B scripts/phase2d_learnability.py \
        --config phase2d/configs/learnability.yaml --out phase2d/learnability

Same 43 training-only function_ids as Phase 2B/2C (scripts/phase2b_learnability.py
select_subset, train.json only), but graphs are rebuilt in memory as fgat-v3.0
and labels come from phase2d/label_ledger_v3.json. Fresh weights, CPU, one
thread, same seed / optimiser / clip / class weights / 300-step budget as the
Phase 2B runner (the loop below mirrors run_variant; the model call differs).

Records, besides the Phase 2B quantities:
  - eval mode vs batch statistics (BatchNorm in train mode, dropout off)
  - batch independence: each graph scored alone vs inside the full subset batch
  - output invariance: comment-blanked, annotation-replaced and renamed sources
  - G1-G15 / S1-S10 pairs: logit distance (must_match pairs must be identical)
  - relation ablation: logits with every edge relabelled as an AST edge
at step 0 (fresh weights) and at the final step. Nothing here measures
generalisation; no validation or test data is read and no checkpoint is saved.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from torch_geometric.data import Batch  # noqa: E402

import phase2b_learnability as L  # noqa: E402
import phase2d_representation_audit as A  # noqa: E402
from src import graph_v3 as G  # noqa: E402
from src.gat_model_v3 import FunctionGATv3  # noqa: E402
from src.hashing import hash_state_dict  # noqa: E402

V2 = ROOT / "data" / "function_graphs_v2"
NAMES = L.NAMES


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def function_graphs(source: bytes) -> list:
    ctx = G.FileContext(source)
    return [G.to_data(G.build_function(ctx, n)) for n in G.function_nodes(ctx.tree.root_node)]


def build_inputs(entries: list[dict]) -> tuple[list, dict, dict]:
    """v3 graphs for the subset plus comment / annotation / rename variants of each."""
    funcs = {f["function_id"]: f for f in json.loads((V2 / "functions.json").read_text())}
    v3 = {r["function_id"]: r for r in json.loads((ROOT / "phase2d" / "label_ledger_v3.json").read_text())}
    graphs, variants, dropped, rows = [], defaultdict(list), [], []
    for e in entries:
        fid, f, r = e["function_id"], funcs[e["function_id"]], v3[e["function_id"]]
        if r["label_v3"] is None:
            dropped.append({"function_id": fid, "role": r["role"]})
            continue
        src = (ROOT / f["path"]).read_bytes()
        tree = G.parse(src)
        idx = [(n.start_byte, n.end_byte) for n in G.function_nodes(tree.root_node)].index(
            (f["start_byte"], f["end_byte"]))
        g = function_graphs(src)[idx]
        g.y = torch.tensor([r["label_v3"]], dtype=torch.long)
        graphs.append(g)
        for name, alt in (("comments_blanked", G.blank_comments(src)),
                          ("comments_replaced_by_annotation_text", A.replace_comments(src, A.ANNOTATION)),
                          ("identifiers_renamed", A.rename_source(src)[0])):
            d = function_graphs(alt)[idx]
            d.y = g.y
            variants[name].append(d)
        rows.append({"function_id": fid, "role": r["role"], "label_v2": e["label"],
                     "label_v3": r["label_v3"], "caveats": r["caveats"], "nodes": int(g.num_nodes),
                     "v3_input": G.model_input_hash(g)})
    info = {
        "rows": rows, "dropped_without_clean_v3_label": dropped,
        "label_v3_differs_from_v2": [x["function_id"] for x in rows if x["label_v3"] != x["label_v2"]],
        "roles": dict(Counter(x["role"] for x in rows)),
        "rows_with_caveats": dict(Counter(c for x in rows for c in x["caveats"])),
        "distinct_v3_inputs": len({x["v3_input"] for x in rows}),
        "v3_input_identical_under_edits": {
            k: sum(G.model_input_hash(a) == G.model_input_hash(b) for a, b in zip(graphs, v))
            for k, v in variants.items()},
    }
    return graphs, dict(variants), info


def captured_pairs() -> list[dict]:
    """G1-G15 and S1-S10 exactly as the representation audit builds them."""
    functions = json.loads((V2 / "functions.json").read_text())
    ledger = {r["function_id"]: r for r in json.loads((V2 / "label_ledger.json").read_text())}
    out, orig = [], A.pair_record

    def capture(pid, title, expect, ga, da, gb, db, *a, **k):
        out.append({"id": pid, "pair": title, "expectation": expect, "a": da, "b": db})
        return orig(pid, title, expect, ga, da, gb, db, *a, **k)

    A.pair_record = capture
    try:
        A.minimal_pairs(functions, ledger)
        A.extra_pairs()
    finally:
        A.pair_record = orig
    return out


def logits_of(model, graphs, relabel_ast: bool = False) -> torch.Tensor:
    b = Batch.from_data_list(graphs)
    et = torch.zeros_like(b.edge_type) if relabel_ast else b.edge_type
    with torch.no_grad():
        return model(b.x, b.edge_index, et, b.batch)[0]


def evaluate(model, graphs, criterion, batch_stats: bool) -> dict:
    m = copy.deepcopy(model)
    m.eval()
    if batch_stats:
        for mod in m.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.train()
    logits = logits_of(m, graphs)
    y = torch.cat([g.y for g in graphs])
    pred = logits.argmax(1)
    cm = np.zeros((4, 4), dtype=int)
    for t, p in zip(y.tolist(), pred.tolist()):
        cm[t, p] += 1
    return {"loss": float(criterion(logits, y)), "accuracy": float((pred == y).float().mean()),
            "confusion": cm.tolist(), "logits_finite": bool(torch.isfinite(logits).all())}


def consistency(model, graphs, variants, pairs) -> dict:
    """Eval-mode output checks on the subset and on the constructed pairs."""
    m = copy.deepcopy(model).eval()
    full = logits_of(m, graphs)
    alone = torch.cat([logits_of(m, [g]) for g in graphs])
    rec = {"batch_independence_max_abs_logit_diff": float((full - alone).abs().max()),
           "invariance_max_abs_logit_diff": {
               k: float((full - logits_of(m, v)).abs().max()) for k, v in variants.items()},
           "relation_ablation_mean_abs_logit_change": float(
               (full - logits_of(m, graphs, relabel_ast=True)).abs().mean()),
           "relation_ablation_prediction_changes": int(
               (full.argmax(1) != logits_of(m, graphs, relabel_ast=True).argmax(1)).sum())}
    prs = []
    for p in pairs:
        la, lb = logits_of(m, [p["a"]]), logits_of(m, [p["b"]])
        prs.append({"id": p["id"], "expectation": p["expectation"],
                    "max_abs_logit_diff": float((la - lb).abs().max()),
                    "same_argmax": bool(la.argmax() == lb.argmax())})
    rec["pairs"] = prs
    return rec


def run_variant(name, cfg, mcfg, v, graphs, variants, pairs) -> dict:
    """Mirrors phase2b_learnability.run_variant (seeding, batching, weights, clip)."""
    tc = cfg["training"]
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    model = FunctionGATv3(node_feature_dim=G.FEATURE_DIM, num_relations=G.NUM_RELATIONS,
                          num_classes=cfg["model"]["num_classes"], hidden_dim=mcfg["hidden_dim"],
                          num_heads=mcfg["num_heads"], dropout=mcfg["dropout"],
                          num_layers=mcfg["num_layers"], norm=v["norm"],
                          norm_groups=v.get("norm_groups", 8),
                          representation=G.REPRESENTATION_VERSION)
    init_hash = hash_state_dict(model.state_dict())
    labels = torch.tensor([int(g.y) for g in graphs])
    counts = torch.bincount(labels, minlength=4).double()
    assert tc["class_weights"] == "balanced_subset"
    cw = (counts.sum() / (len(counts) * counts)).float()
    criterion = nn.CrossEntropyLoss(weight=cw)
    optim = torch.optim.Adam(model.parameters(), lr=tc["learning_rate"])

    steps, checkpoints, ckpts, first_grad = [], {}, set(tc["checkpoints"]), None

    def checkpoint(step):
        checkpoints[step] = {"eval_mode": evaluate(model, graphs, criterion, False),
                             "bn_batch_stats": evaluate(model, graphs, criterion, True)}

    checkpoint(0)
    fresh = consistency(model, graphs, variants, pairs)
    step, epoch, skipped = 0, 0, 0
    n, bs = len(graphs), tc["batch_size"]
    while step < tc["max_steps"]:
        order = torch.randperm(n, generator=gen).tolist()
        for i in range(0, n, bs):
            if step >= tc["max_steps"]:
                break
            idx = order[i:i + bs]
            if len(idx) < 2:
                skipped += 1
                continue
            model.train()
            b = Batch.from_data_list([graphs[j] for j in idx])
            before = [p.detach().clone() for p in model.parameters()]
            optim.zero_grad()
            logits, _ = model(b.x, b.edge_index, b.edge_type, b.batch)
            loss = criterion(logits, b.y)
            loss.backward()
            gnorm = float(torch.norm(torch.stack([p.grad.norm() for p in model.parameters()
                                                  if p.grad is not None])))
            if first_grad is None:
                first_grad = {pn: (None if p.grad is None else float(p.grad.norm()))
                              for pn, p in model.named_parameters()}
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=tc["grad_clip_norm"])
            optim.step()
            upd = float(torch.norm(torch.stack([(p.detach() - q).norm()
                                                for p, q in zip(model.parameters(), before)])))
            step += 1
            steps.append({"step": step, "epoch": epoch, "batch_size": len(idx), "loss": float(loss),
                          "grad_norm_preclip": gnorm, "update_norm": upd})
            if step in ckpts:
                checkpoint(step)
        epoch += 1
    # GATConv relations absent from the first batch get no gradient; report, do not fail
    no_grad = [k for k, x in first_grad.items() if x is None or x == 0.0]
    return {"variant": name, "model_identity": model.identity(),
            "parameters": sum(p.numel() for p in model.parameters()),
            "class_weights": [round(float(x), 6) for x in cw],
            "init_state_sha256": init_hash, "final_state_sha256": hash_state_dict(model.state_dict()),
            "epochs_started": epoch, "skipped_singleton_batches": skipped,
            "parameters_without_gradient_at_step1": no_grad,
            "loss_finite": all(math.isfinite(s["loss"]) for s in steps),
            "steps": steps, "checkpoints": {str(k): c for k, c in checkpoints.items()},
            "consistency_fresh_weights": fresh,
            "consistency_final": consistency(model, graphs, variants, pairs)}


def judge(r: dict, crit: dict, last: str) -> dict:
    ck = r["checkpoints"]
    ev = {int(k): c["eval_mode"]["accuracy"] for k, c in ck.items()}
    bs = {int(k): c["bn_batch_stats"]["accuracy"] for k, c in ck.items()}
    late = [a for s, a in ev.items() if s >= crit["eval_mode_stable_from_step"]]
    gap = abs(ev[int(last)] - bs[int(last)])
    out = {"eval_mode_accuracy_by_step": ev, "batch_stats_accuracy_by_step": bs,
           "final_eval_vs_batch_stats_gap": gap, "min_eval_mode_accuracy_from_step": min(late),
           "meets_gap_criterion": gap <= crit["eval_mode_vs_batch_stats_gap_max"],
           "meets_stability_criterion": min(late) >= crit["eval_mode_stable_min"]}
    for when in ("consistency_fresh_weights", "consistency_final"):
        c = r[when]
        tol_b, tol_i = crit["batch_independence_max_abs_logit_diff"], crit["invariance_max_abs_logit_diff"]
        match = [p for p in c["pairs"] if p["expectation"] == "must_match"]
        differ = [p for p in c["pairs"] if p["expectation"] == "must_differ"]
        out[when] = {
            "batch_independent": c["batch_independence_max_abs_logit_diff"] <= tol_b,
            "edit_invariant": all(x <= tol_i for x in c["invariance_max_abs_logit_diff"].values()),
            "must_match_pairs_identical": all(p["max_abs_logit_diff"] <= tol_i for p in match),
            "must_differ_pairs_with_output_difference_above_tol":
                f"{sum(p['max_abs_logit_diff'] > tol_i for p in differ)}/{len(differ)}",
            "must_differ_pairs_with_different_argmax":
                f"{sum(not p['same_argmax'] for p in differ)}/{len(differ)}",
        }
    return out


def plot(results: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, r in results.items():
        axes[0].plot([s["step"] for s in r["steps"]], [s["loss"] for s in r["steps"]], label=name, lw=1)
        ck = sorted(int(k) for k in r["checkpoints"])
        for mode, ls in (("eval_mode", "-"), ("bn_batch_stats", ":")):
            axes[1].plot(ck, [r["checkpoints"][str(k)][mode]["accuracy"] for k in ck], ls,
                         marker="o", ms=3, label=f"{name} ({mode})")
    axes[0].set(xlabel="optimiser step", ylabel="mini-batch loss", yscale="log",
                title="Training loss (training subset)")
    axes[1].set(xlabel="optimiser step", ylabel="accuracy", ylim=(0, 1.02),
                title="Accuracy on the SAME subset")
    axes[1].legend(fontsize=7)
    fig.suptitle("Phase 2D FunctionGATv3 on fgat-v3.0: exploratory, not generalisation", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="phase2d/configs/learnability.yaml")
    ap.add_argument("--out", default="phase2d/learnability")
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite")
    cfg_path = ROOT / args.config
    dcfg = yaml.safe_load(cfg_path.read_text())
    base_path = ROOT / dcfg["base_config"]
    cfg = yaml.safe_load(base_path.read_text())
    tc = cfg["training"]
    assert tc["device"] == "cpu" and tc["max_steps"] <= 300
    torch.set_num_threads(tc["threads"])
    torch.use_deterministic_algorithms(tc["deterministic_algorithms"], warn_only=True)

    entries, subset_info = L.select_subset(cfg)
    graphs, variants, inputs = build_inputs(entries)
    pairs = captured_pairs()
    results = {name: run_variant(name, cfg, dcfg["model"], v, graphs, variants, pairs)
               for name, v in dcfg["variants"].items()}

    last, crit = str(tc["max_steps"]), dcfg["criteria"]
    a, b = results["v3_groupnorm"], results["v3_groupnorm_repeat"]
    repro = {"same_init_state": a["init_state_sha256"] == b["init_state_sha256"],
             "same_final_state": a["final_state_sha256"] == b["final_state_sha256"],
             "identical_loss_curve": [s["loss"] for s in a["steps"]] == [s["loss"] for s in b["steps"]],
             "identical_checkpoint_metrics": a["checkpoints"] == b["checkpoints"]}
    repro["bitwise_identical"] = all(repro.values())
    p2c = json.loads((ROOT / "phase2c" / "normalization" / "summary.json").read_text())["variants"]

    out.mkdir(parents=True)
    summary = {
        "status": "exploratory_non_confirmatory",
        "config": str(Path(args.config)), "config_sha256": sha256_file(cfg_path),
        "base_config": dcfg["base_config"], "base_config_sha256": sha256_file(base_path),
        "inputs_sha256": {"src/graph_v3.py": sha256_file(ROOT / "src" / "graph_v3.py"),
                          "src/gat_model_v3.py": sha256_file(ROOT / "src" / "gat_model_v3.py"),
                          "phase2d/label_ledger_v3.json":
                              sha256_file(ROOT / "phase2d" / "label_ledger_v3.json")},
        "torch": torch.__version__, "threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "representation": G.REPRESENTATION_VERSION, "feature_dim": G.FEATURE_DIM,
        "num_relations": G.NUM_RELATIONS,
        "subset": {**{k: v for k, v in subset_info.items() if k != "function_ids"},
                   "function_ids_sha256": hashlib.sha256(
                       json.dumps(subset_info["function_ids"]).encode()).hexdigest()},
        "v3_inputs": {k: v for k, v in inputs.items() if k != "rows"},
        "groupnorm_repeat_reproducibility": repro,
        "model_identities_distinct": len({r["model_identity"]["identity_sha256"]
                                          for r in results.values()}) == 2,
        "variants": {n: {"model_identity": r["model_identity"], "parameters": r["parameters"],
                         "final_state_sha256": r["final_state_sha256"],
                         "loss_first": r["steps"][0]["loss"], "loss_last": r["steps"][-1]["loss"],
                         "loss_finite": r["loss_finite"],
                         "parameters_without_gradient_at_step1": len(r["parameters_without_gradient_at_step1"]),
                         "final_eval_mode": r["checkpoints"][last]["eval_mode"],
                         "final_bn_batch_stats": r["checkpoints"][last]["bn_batch_stats"],
                         "consistency_fresh_weights": {k: v for k, v in r["consistency_fresh_weights"].items()
                                                       if k != "pairs"},
                         "consistency_final": {k: v for k, v in r["consistency_final"].items() if k != "pairs"},
                         "pairs_final": r["consistency_final"]["pairs"],
                         **judge(r, crit, last)}
                     for n, r in results.items()},
        "phase2c_v2_reference": {k: {"eval_mode_accuracy_by_step": p2c[k]["eval_mode_accuracy_by_step"],
                                     "batch_stats_accuracy_by_step": p2c[k]["batch_stats_accuracy_by_step"]}
                                 for k in ("batchnorm_reference", "groupnorm")},
        "caveat": "Training-subset fit and constructed-input consistency only; no validation or "
                  "test data was read and no checkpoint was written. Memorising 43 graphs is not "
                  "evidence of generalisation; a non-zero logit difference on a pair is not evidence "
                  "that either input is (in)vulnerable. One seed does not rank architectures.",
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(out / "runs.json", "w") as f:
        json.dump({"inputs": inputs, "results": results}, f)
    plot({k: v for k, v in results.items() if k != "v3_groupnorm_repeat"}, out / "curves.png")
    print(json.dumps({k: summary[k] for k in ("v3_inputs", "groupnorm_repeat_reproducibility",
                                              "model_identities_distinct")}, indent=1))
    for n, v in summary["variants"].items():
        print(n, json.dumps({k: v[k] for k in (
            "parameters", "loss_first", "loss_last", "eval_mode_accuracy_by_step",
            "batch_stats_accuracy_by_step", "final_eval_vs_batch_stats_gap",
            "meets_gap_criterion", "meets_stability_criterion", "parameters_without_gradient_at_step1",
            "consistency_fresh_weights", "consistency_final")}, indent=1))
        print("  pairs", [(p["id"], round(p["max_abs_logit_diff"], 5), p["same_argmax"])
                          for p in v["pairs_final"]])


if __name__ == "__main__":
    main()
