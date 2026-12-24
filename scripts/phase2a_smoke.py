"""Phase 2A integration smoke test: run the FunctionGAT-FedAvg loop, then check it.

Runs src.fl_loop.run() with phase2a/configs/smoke_fgat_fedavg.yaml (fresh
FunctionGAT, FedAvg, DP off, SecAgg off, mock chain and lifecycle, 3 clients
of unequal size, 2 rounds, a small client_train subset), then checks the run's
artifacts. Tampering checks work on copies under <run>/smoke_checks/; the
run's own artifacts are not modified. Writes <run>/smoke_checks.json and exits
non-zero if any check fails. Smoke metrics are not results.

    .venv/bin/python scripts/phase2a_smoke.py [--config phase2a/configs/smoke_fgat_fedavg.yaml]
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src import fl_loop  # noqa: E402
from src import provenance as prov  # noqa: E402
from src.aggregator import FedAvgAggregator  # noqa: E402
from src.client import ClientUpdate  # noqa: E402
from src.graph_data import _partition, _smoke_subset, split_record  # noqa: E402
from src.lifecycle import MockLifecycleChain  # noqa: E402
from src.mock_chain import MockPureChain  # noqa: E402
from src.splits import load_split  # noqa: E402
from src.validator import Validator  # noqa: E402

HISTORICAL_CKPT = "outputs/paper1/best_slither_function_gat.pt"

checks: list[dict] = []


def check(name: str, ok: bool, **detail) -> None:
    checks.append({"check": name, "passed": bool(ok), **detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {json.dumps(detail, default=str)[:200]}")


def load_json(p: Path):
    with open(p) as f:
        return json.load(f)


def replay_chain(ledger: dict, round_: int, path: Path, weights=None,
                 extra_updates: list | None = None) -> MockPureChain:
    """A fresh mock chain holding one round's posted updates and global entry."""
    chain = MockPureChain(str(path), num_validators=4, quorum=3)
    for u in ledger["updates"]:
        if u["round"] == round_:
            chain.submit_update(round_, u["client_id"], u["update_hash"])
    for cid, h in extra_updates or []:
        chain.submit_update(round_, cid, h)
    g = next(g for g in ledger["globals"] if g["round"] == round_)
    chain.submit_global(round_, g["global_model_hash"], g["aggregation_rule"],
                        weights if weights is not None else g["weights"],
                        g["client_update_hashes"], g["evidence_hash"])
    return chain


def verdict(artifact_dir: Path, chain: MockPureChain, round_: int):
    return Validator("smoke_validator", str(artifact_dir), require_metadata=True).verify_round(
        round_, chain)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="phase2a/configs/smoke_fgat_fedavg.yaml")
    ap.add_argument("--experiment-name", help="override experiment_name (new output dir)")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.experiment_name:
        cfg["experiment_name"] = args.experiment_name
    run_dir = Path(cfg["output_root"]) / cfg["experiment_name"]

    print(f"== running {run_dir}")
    fl_loop.run(copy.deepcopy(cfg))

    results = run_dir / "results"
    arts = results / "artifacts"
    work = run_dir / "smoke_checks"
    work.mkdir()
    final = load_json(results / "final_metrics.json")
    record = load_json(run_dir / "run_provenance.json")
    ledger = load_json(results / "chain_ledger.json")
    rounds = cfg["federated"]["rounds"]
    print("\n== checks")

    # 1. Aggregation and validator quorum.
    vlog = load_json(results / "verification_log.json")
    check("all_rounds_finalized", final["rounds_finalized"] == rounds and
          final["rounds_rejected"] == 0, finalized=final["rounds_finalized"])
    check("all_validator_verdicts_ok",
          all(v["verdict"] == "OK" for v in vlog["verdicts"]) and len(vlog["verdicts"]) == 4 * rounds,
          verdicts=len(vlog["verdicts"]))

    # 2. Unequal client sizes, weights derived from committed metadata.
    sizes = {}
    for r in range(1, rounds + 1):
        metas = {m["client_id"]: m for m in (load_json(p) for p in sorted(arts.glob(f"round{r:03d}_client_*_meta.json")))}
        total = sum(m["num_samples"] for m in metas.values())
        g = next(g for g in ledger["globals"] if g["round"] == r)
        ok = all(abs(g["weights"][c] - m["num_samples"] / total) < 1e-12 for c, m in metas.items())
        sizes = {c: m["num_samples"] for c, m in metas.items()}
        check(f"round{r}_weights_equal_n_i_over_N", ok, weights=g["weights"], sizes=sizes)
    check("unequal_client_sizes", len(set(sizes.values())) == len(sizes), sizes=sizes)
    bs = cfg["federated"]["batch_size"]
    expect_skips = {c: rounds * cfg["federated"]["local_epochs"] * int(n % bs == 1)
                    for c, n in sizes.items()}
    check("singleton_batchnorm_batches_skipped_not_crashed",
          final["skipped_singleton_batches"] == expect_skips,
          skipped=final["skipped_singleton_batches"], expected=expect_skips)

    # 3. Validator rejections on copies of round 1.
    def fresh_copy(tag: str) -> Path:
        d = work / tag
        shutil.copytree(arts, d)
        return d

    d = fresh_copy("control")
    v = verdict(d, replay_chain(ledger, 1, d / "ledger.json"), 1)
    check("replayed_round_accepted_control", v.verdict == "OK", reason=v.reason)

    d = fresh_copy("tamper_num_samples")
    p = d / "round001_client_01_meta.json"
    m = load_json(p)
    m["num_samples"] *= 3
    p.write_text(json.dumps(m))
    v = verdict(d, replay_chain(ledger, 1, d / "ledger.json"), 1)
    check("reject_inflated_num_samples_metadata",
          v.verdict == "REJECT" and v.reason == "client_hash_mismatch:client_01", reason=v.reason)

    d = fresh_copy("tamper_meta_round")
    p = d / "round001_client_02_meta.json"
    m = load_json(p)
    m["round"] = 2
    p.write_text(json.dumps(m))
    v = verdict(d, replay_chain(ledger, 1, d / "ledger.json"), 1)
    check("reject_metadata_for_wrong_round",
          v.verdict == "REJECT" and v.reason == "metadata_mismatch:client_02", reason=v.reason)

    d = fresh_copy("tamper_posted_weights")
    clients = sorted(sizes)
    uniform = {c: 1.0 / len(clients) for c in clients}
    v = verdict(d, replay_chain(ledger, 1, d / "ledger.json", weights=uniform), 1)
    check("reject_posted_weights_inconsistent_with_metadata",
          v.verdict == "REJECT" and v.reason == "weights_mismatch", reason=v.reason)

    d = fresh_copy("tamper_weights_sum")
    g1 = next(g for g in ledger["globals"] if g["round"] == 1)
    inflated = {c: w * 1.5 for c, w in g1["weights"].items()}
    v = verdict(d, replay_chain(ledger, 1, d / "ledger.json", weights=inflated), 1)
    check("reject_weights_not_summing_to_one",
          v.verdict == "REJECT" and v.reason == "weights_do_not_sum_to_one", reason=v.reason)

    d = fresh_copy("tamper_client_state")
    p = d / "round001_client_00.pt"
    st = torch.load(p, weights_only=True)
    k = next(k for k, t in st.items() if t.is_floating_point())
    st[k] = st[k] + 1e-3
    torch.save(st, p)
    v = verdict(d, replay_chain(ledger, 1, d / "ledger.json"), 1)
    check("reject_modified_client_update",
          v.verdict == "REJECT" and v.reason == "client_hash_mismatch:client_00", reason=v.reason)

    # 4. Duplicate client updates.
    d = fresh_copy("duplicate_update")
    v = verdict(d, replay_chain(ledger, 1, d / "ledger.json",
                                extra_updates=[("client_00", "0" * 64)]), 1)
    check("reject_duplicate_client_commitment",
          v.verdict == "REJECT" and v.reason == "duplicate_client_update:client_00", reason=v.reason)
    st = torch.load(arts / "round001_client_00.pt", weights_only=True)
    upd = ClientUpdate("client_00", 1, st, "h", sizes["client_00"])
    try:
        FedAvgAggregator().aggregate([upd, upd], 1)
        check("aggregator_refuses_duplicate_client_updates", False)
    except ValueError as exc:
        check("aggregator_refuses_duplicate_client_updates", True, error=str(exc)[:80])

    # 5. Lifecycle prediction binding.
    split_dir = cfg["dataset"]["split_dir"]
    inventory = {r["graph_id"]: r for r in
                 load_json(Path(split_dir) / "graph_inventory.json")["records"]}
    val_ids = {e["graph_id"] for e in load_split(split_dir, "val")}
    test_ids = {e["graph_id"] for e in load_split(split_dir, "test")}
    lc = load_json(results / "vuln_lifecycle.json")
    accepted = {g["round"]: g["global_model_hash"] for g in ledger["globals"]}
    held = set(record["split"]["subset_meta"]["holdout_families"])
    src_cache: dict[str, str] = {}
    bad = []
    for e in lc.values():
        inv = inventory.get(e["function_id"])
        if inv is None:
            bad.append((e["function_id"], "not_in_inventory"))
            continue
        sp = inv["source_path"]
        if sp not in src_cache:
            src_cache[sp] = prov.sha256_file(ROOT / sp)
        if not (e["contract_hash"] == e["contract_version_hash"] == inv["source_sha256"]
                == src_cache[sp]):
            bad.append((e["function_id"], "contract_hash"))
        if e["model_hash"] != accepted[e["round"]]:
            bad.append((e["function_id"], "model_hash"))
        if inv["family_id"] not in held or e["function_id"] in val_ids | test_ids:
            bad.append((e["function_id"], "not_from_selection_holdout"))
        if not e["prediction_evidence_hash"] or e["state"] != "VERIFIED":
            bad.append((e["function_id"], "evidence_or_state"))
    check("lifecycle_entries_bound_to_source_file_model_and_holdout",
          len(lc) > 0 and not bad, entries=len(lc), failures=bad[:5],
          lifecycle_failures=final["lifecycle_failures"])

    # 6. Duplicate lifecycle report.
    lc_copy = work / "vuln_lifecycle_copy.json"
    shutil.copyfile(results / "vuln_lifecycle.json", lc_copy)
    chain_lc = MockLifecycleChain(str(lc_copy))
    e = next(iter(lc.values()))
    kwargs = dict(contract_hash=e["contract_hash"], vuln_class=e["vuln_class"],
                  evidence_hash=e["evidence_hash"], round_=e["round"],
                  confidence=e["confidence"], function_id=e["function_id"],
                  model_hash=e["model_hash"], contract_version_hash=e["contract_version_hash"],
                  prediction_evidence_hash=e["prediction_evidence_hash"])
    try:
        chain_lc.report_vuln(**kwargs)
        check("lifecycle_rejects_duplicate_report", False)
    except ValueError as exc:
        check("lifecycle_rejects_duplicate_report", True, error=str(exc)[:80])
    chain_lc.report_vuln(**{**kwargs, "round_": rounds + 1})
    check("lifecycle_accepts_same_function_in_new_round", True)

    # 7. Duplicate graph contents: fixed manifests and the smoke subset.
    splits = {s: load_split(split_dir, s) for s in ("train", "val", "test")}
    content = {s: {e["content_sha256"] for e in rows} for s, rows in splits.items()}
    check("fixed_manifests_share_no_graph_content",
          not (content["train"] & content["val"]) and not (content["train"] & content["test"])
          and not (content["val"] & content["test"]),
          sizes={s: len(r) for s, r in splits.items()})
    sub = cfg["dataset"]["subset"]
    pool, sel, _ = _smoke_subset(load_split(split_dir, "client_train"), sub)
    parts = _partition(pool, cfg["clients"]["num_clients"], cfg["clients"]["data_split"],
                       np.random.default_rng(cfg["clients"]["partition_seed"]),
                       cfg["clients"].get("dirichlet_alpha", 0.5),
                       cfg["clients"].get("size_fractions"))
    rec_clients = record["split"]["clients"]
    same = all(prov.ids_sha256([e["graph_id"] for e in p]) == c["graph_ids_sha256"]
               for p, c in zip(parts, rec_clients))
    train_c = {e["content_sha256"] for p in parts for e in p}
    check("smoke_holdout_shares_no_content_with_client_data",
          same and not (train_c & {e["content_sha256"] for e in sel}),
          reconstructed_partition_matches_record=same,
          holdout_dropped_as_duplicate=record["split"]["subset_meta"][
              "holdout_dropped_as_duplicate_of_train"])
    check("train_manifest_contains_duplicate_contents_by_policy",
          len(splits["train"]) > len(content["train"]),
          train_graphs=len(splits["train"]), distinct_contents=len(content["train"]))

    # 8. Provenance and warm-start verification.
    srec = split_record(split_dir)
    permitted = {e["graph_id"] for e in splits["train"]}
    sel_ckpt = arts / "global_model_selected.pt"
    try:
        side = prov.verify_warm_start(sel_ckpt, srec, permitted)
        check("new_checkpoint_sidecar_verifies", side["selected_on"] != "test",
              selected_on=side["selected_on"])
    except prov.CheckpointProvenanceError as exc:
        check("new_checkpoint_sidecar_verifies", False, error=str(exc))

    def expect_reject(name: str, path: Path, srec_=srec, permitted_=permitted) -> None:
        try:
            prov.verify_warm_start(path, srec_, permitted_)
            check(name, False)
        except prov.CheckpointProvenanceError as exc:
            check(name, True, error=str(exc)[:120])

    expect_reject("reject_historical_checkpoint_without_sidecar", ROOT / HISTORICAL_CKPT)
    t = work / "ckpt_tampered.pt"
    shutil.copyfile(sel_ckpt, t)
    shutil.copyfile(prov.sidecar_path(sel_ckpt), prov.sidecar_path(t))
    with open(t, "ab") as f:
        f.write(b"\0")
    expect_reject("reject_checkpoint_hash_mismatch", t)
    for tag, mutate in (
        ("reject_checkpoint_from_other_split",
         lambda s: s["split"]["manifests"].update(val="0" * 64)),
        ("reject_checkpoint_selected_on_test", lambda s: s.update(selected_on="test")),
    ):
        c = work / f"{tag}.pt"
        shutil.copyfile(sel_ckpt, c)
        s = load_json(prov.sidecar_path(sel_ckpt))
        mutate(s)
        prov.sidecar_path(c).write_text(json.dumps(s))
        expect_reject(tag, c)
    expect_reject("reject_checkpoint_trained_outside_permitted_ids", sel_ckpt,
                  permitted_=permitted - set(list(load_json(
                      prov.sidecar_path(sel_ckpt))["training_graph_ids"])[:1]))
    need = ("source", "environment", "config_resolved", "seed", "partition_seed", "split",
            "checkpoints", "confirmatory")
    check("run_provenance_complete",
          all(k in record for k in need) and record["confirmatory"] is False
          and record["config_resolved"]["blockchain"]["private_key"] == "",
          missing=[k for k in need if k not in record],
          non_confirmatory=record["non_confirmatory_reasons"])
    check("test_never_loaded_in_smoke",
          record["split"]["test_loaded"] is False and final["final_metrics_split"] == "not_evaluated"
          and final["per_round_eval_split"] != "test")

    # 9. The loop refuses a historical warm start before writing anything.
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["experiment_name"] = cfg["experiment_name"] + "_historical_warmstart"
    bad_cfg["federated"]["init_checkpoint"] = HISTORICAL_CKPT
    bad_dir = Path(bad_cfg["output_root"]) / bad_cfg["experiment_name"]
    try:
        fl_loop.run(bad_cfg)
        check("fl_loop_refuses_historical_warm_start", False)
    except prov.CheckpointProvenanceError as exc:
        check("fl_loop_refuses_historical_warm_start", not bad_dir.exists(),
              error=str(exc)[:120], output_dir_created=bad_dir.exists())

    passed = sum(c["passed"] for c in checks)
    with open(run_dir / "smoke_checks.json", "w") as f:
        json.dump({"config": args.config, "passed": passed, "total": len(checks),
                   "checks": checks}, f, indent=1)
    print(f"\n== {passed}/{len(checks)} checks passed; {run_dir / 'smoke_checks.json'}")
    sys.exit(0 if passed == len(checks) else 1)


if __name__ == "__main__":
    main()
