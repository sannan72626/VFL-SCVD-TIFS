"""Normalization diagnostic for FunctionGAT (Phase 2C, exploratory).

    env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B scripts/phase2c_normalization.py \
        --config phase2c/configs/normalization.yaml --out phase2c/normalization

Reuses the Phase 2B learnability runner unchanged (same training-only subset,
seed, model dimensions, optimiser, 300-step budget, checkpoints). The only
difference between variants is the module put in place of each
nn.BatchNorm1d after FunctionGAT is constructed; src/gat_model.py is not
modified. LayerNorm and GroupNorm normalise each node (or graph embedding)
on its own, so eval mode and train mode differ only by dropout.

Training-subset fit is not evidence of generalisation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import phase2b_learnability as L  # noqa: E402
from src.gat_model import FunctionGAT  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def swap_norms(model: nn.Module, norm: str, groups: int = 8) -> list[str]:
    """Replace every BatchNorm1d in place; returns the replaced module names."""
    replaced = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.BatchNorm1d):
            continue
        c = mod.num_features
        new = {"layernorm": lambda: nn.LayerNorm(c),
               "groupnorm": lambda: nn.GroupNorm(groups, c)}[norm]()
        parent, _, attr = name.rpartition(".")
        owner = model.get_submodule(parent) if parent else model
        if isinstance(owner, (nn.Sequential, nn.ModuleList)):
            owner[int(attr)] = new
        else:
            setattr(owner, attr, new)
        replaced.append(name)
    return replaced


def factory(norm: str, groups: int, record: dict):
    def build(**kw):
        m = FunctionGAT(**kw)
        if norm != "batchnorm":
            record["replaced"] = swap_norms(m, norm, groups)
        record["norm_modules"] = sorted({type(x).__name__ for x in m.modules()
                                         if isinstance(x, (nn.BatchNorm1d, nn.LayerNorm, nn.GroupNorm))})
        record["parameters"] = sum(p.numel() for p in m.parameters())
        return m
    return build


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="phase2c/configs/normalization.yaml")
    ap.add_argument("--out", default="phase2c/normalization")
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite")
    cfg_path = ROOT / args.config
    ncfg = yaml.safe_load(cfg_path.read_text())
    base_path = ROOT / ncfg["base_config"]
    cfg = yaml.safe_load(base_path.read_text())
    tc = cfg["training"]
    assert tc["device"] == "cpu" and tc["max_steps"] <= 300
    torch.set_num_threads(tc["threads"])
    torch.use_deterministic_algorithms(tc["deterministic_algorithms"], warn_only=True)

    entries, subset_info = L.select_subset(cfg)
    graphs = L.load_graphs(entries)

    results, info = {}, {}
    for name, v in ncfg["variants"].items():
        rec = {}
        build = factory(v["norm"], v.get("groups", 8), rec)
        L.FunctionGAT = build            # run_variant builds the model through this name
        try:
            r = L.run_variant(name, cfg, {}, graphs)
        finally:
            L.FunctionGAT = FunctionGAT
        results[name] = r
        info[name] = {**rec, "norm": v["norm"], "groups": v.get("groups")}
        info[name]["final_state_sha256"] = r["final_state_sha256"]
    crit = ncfg["criteria"]
    last = str(tc["max_steps"])
    summary_variants = {}
    for name, r in results.items():
        ck = r["checkpoints"]
        ev = {int(k): c["eval_mode"]["accuracy"] for k, c in ck.items()}
        bs = {int(k): c["bn_batch_stats"]["accuracy"] for k, c in ck.items()}
        gap = abs(ev[int(last)] - bs[int(last)])
        late = [a for s, a in ev.items() if s >= crit["eval_mode_stable_from_step"]]
        summary_variants[name] = {
            **info[name],
            "eval_mode_accuracy_by_step": ev,
            "batch_stats_accuracy_by_step": bs,
            "final_eval_mode": ck[last]["eval_mode"],
            "loss_first": r["steps"][0]["loss"], "loss_last": r["steps"][-1]["loss"],
            "first_step_every_parameter_has_gradient": r["verdict"]["first_step_every_parameter_has_gradient"],
            "loss_finite": r["verdict"]["loss_finite"],
            "skipped_singleton_batches": r["skipped_singleton_batches"],
            "final_eval_vs_batch_stats_gap": gap,
            "min_eval_mode_accuracy_from_step": min(late),
            "meets_gap_criterion": gap <= crit["eval_mode_vs_batch_stats_gap_max"],
            "meets_stability_criterion": min(late) >= crit["eval_mode_stable_min"],
        }
    p2b = json.loads((ROOT / "phase2b" / "learnability" / "summary.json").read_text())
    ref_matches_p2b = (results["batchnorm_reference"]["final_state_sha256"]
                       == p2b["variants"]["reference"]["final_state_sha256"])
    rep = (results["layernorm"]["final_state_sha256"]
           == results["layernorm_repeat"]["final_state_sha256"]
           and results["layernorm"]["checkpoints"] == results["layernorm_repeat"]["checkpoints"])

    out.mkdir(parents=True)
    summary = {
        "status": "exploratory_non_confirmatory",
        "config": str(Path(args.config)), "config_sha256": sha256_file(cfg_path),
        "base_config": ncfg["base_config"], "base_config_sha256": sha256_file(base_path),
        "torch": torch.__version__, "threads": torch.get_num_threads(),
        "subset": {k: v for k, v in subset_info.items() if k != "function_ids"},
        "subset_function_ids_sha256": hashlib.sha256(
            json.dumps(subset_info["function_ids"]).encode()).hexdigest(),
        "batchnorm_reference_reproduces_phase2b_reference": ref_matches_p2b,
        "layernorm_repeat_bitwise_identical": rep,
        "variants": summary_variants,
        "caveat": "Training-subset fit only; no validation or test data was read. "
                  "Memorising 43 graphs is not evidence of generalisation, and one seed "
                  "does not rank normalization schemes.",
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(out / "runs.json", "w") as f:
        json.dump(results, f)
    L.plot({k: v for k, v in results.items() if k != "layernorm_repeat"}, out / "curves.png")
    print(json.dumps({k: {kk: summary_variants[k][kk] for kk in
                          ("norm_modules", "parameters", "eval_mode_accuracy_by_step",
                           "batch_stats_accuracy_by_step", "loss_last",
                           "final_eval_vs_batch_stats_gap", "min_eval_mode_accuracy_from_step")}
                      for k in summary_variants}, indent=1))
    print("reference reproduces phase2b:", ref_matches_p2b, "| layernorm repeat identical:", rep)


if __name__ == "__main__":
    main()
