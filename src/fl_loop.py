"""Main FL orchestrator for the verifiable FL-SCVD simulation.

Runs the full federated training loop with the verifiability protocol:
  client local training -> client commit on UpdateRegistry
  -> aggregator FedAvg -> aggregator commit on ModelRegistry
  -> validator committee recomputes -> verdicts on VerificationLog
  -> finalize round (or roll back to previous global)
  -> evaluate global model on held-out test set
  -> append a row to the round-metrics CSV (visible to `tail -f`)

CLI flags can override any top-level config key without editing the YAML.

    python -m src.fl_loop --config configs/config.yaml \\
        --experiment-name dp_run --dp-enabled true
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import logging
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset

from .aggregator import FedAvgAggregator
from .evidence_policy import policy_for_run
from .trust_aggregator import FLTrustAggregator, KrumAggregator
from .client import FederatedClient
from .data import build_federated_datasets, build_federated_datasets_smartbugs, make_loader
from .hashing import hash_state_dict
from .lifecycle import (
    V3_PREDICTION_SCHEMA,
    MockLifecycleChain,
    contract_source_hash,
    hash_prediction_evidence,
    prediction_evidence_record,
)
from .metrics import compute_classification_metrics
from .mock_chain import MockPureChain
from .model import build_model_from_config
from . import model_binding as mb
from .model_dispatch import evidence_status as model_evidence_status
from .model_dispatch import graph_forward, node_evidence_available
from .modes import (mode_summary, refuse_existing_outputs,
                    refuse_unimplemented_full_training, validate_config)
from . import provenance as prov
from .plots import generate_all as generate_plots
from .validator import Validator


# ----------------------------- utilities -----------------------------------


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_config(path: str) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def _str_to_bool(s: str) -> bool:
    return s.lower() in {"1", "true", "yes", "y", "on"}


def _apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Map a small set of common flags into the nested config."""
    if args.experiment_name is not None:
        cfg["experiment_name"] = args.experiment_name
    if args.rounds is not None:
        cfg["federated"]["rounds"] = args.rounds
    if args.num_clients is not None:
        cfg["clients"]["num_clients"] = args.num_clients
    if args.split is not None:
        cfg["clients"]["data_split"] = args.split
    if args.dp_enabled is not None:
        cfg["privacy"]["dp_enabled"] = _str_to_bool(args.dp_enabled)
    if args.client_attack_enabled is not None:
        cfg["attack"]["client_attack_enabled"] = _str_to_bool(args.client_attack_enabled)
    if args.attack_type is not None:
        cfg["attack"]["attack_type"] = args.attack_type
    if args.malicious_ratio is not None:
        cfg["attack"]["malicious_ratio"] = args.malicious_ratio
    if args.aggregator_dishonest is not None:
        cfg["attack"]["aggregator_dishonest"] = _str_to_bool(args.aggregator_dishonest)
    if args.aggregation_rule is not None:
        cfg.setdefault("aggregation", {})["rule"] = args.aggregation_rule
    if args.secagg_enabled is not None:
        cfg["privacy"]["secagg_enabled"] = _str_to_bool(args.secagg_enabled)
    if args.dishonest_evidence is not None:
        cfg["attack"]["dishonest_evidence"] = _str_to_bool(args.dishonest_evidence)
    if hasattr(args, "fedprox_mu") and args.fedprox_mu is not None:
        cfg.setdefault("federated", {})["fedprox_mu"] = args.fedprox_mu
    if hasattr(args, "clip_norm") and args.clip_norm is not None:
        cfg.setdefault("privacy", {})["clip_norm"] = args.clip_norm
    if hasattr(args, "noise_sigma") and args.noise_sigma is not None:
        cfg.setdefault("privacy", {})["noise_sigma"] = args.noise_sigma
    if hasattr(args, "dirichlet_alpha") and args.dirichlet_alpha is not None:
        cfg.setdefault("clients", {})["dirichlet_alpha"] = args.dirichlet_alpha
    if hasattr(args, "blockchain_backend") and args.blockchain_backend is not None:
        cfg.setdefault("blockchain", {})["backend"] = args.blockchain_backend
    return cfg


def _setup_logging(log_path: str) -> logging.Logger:
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    logger = logging.getLogger("fl_scvd")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


LIFECYCLE_MIN_CONFIDENCE_PCT = 30.0


def _lifecycle_reportable(pred_class: int, confidence_pct: float) -> bool:
    """Predictions submitted to the lifecycle store: non-clean, >= 30% confidence."""
    return pred_class != 0 and confidence_pct >= LIFECYCLE_MIN_CONFIDENCE_PCT


def _state_delta(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]
                 ) -> dict[str, Any]:
    """Tensors that differ between two states and the L2 norm of the difference."""
    changed = [k for k in after if not torch.equal(after[k].cpu(), before[k].cpu())]
    sq = sum(float(((after[k].cpu().double() - before[k].cpu().double()) ** 2).sum())
             for k in after)
    return {"tensors_changed": len(changed), "tensors_total": len(after), "delta_l2": sq ** 0.5}


def _evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    model_type: str = "transformer",
) -> dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        if model_type == "gat":
            for batch in loader:
                batch = batch.to(device)
                logits, _ = graph_forward(model, batch)
                loss = criterion(logits, batch.y)
                losses.append(loss.item())
                y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
                y_true.extend(batch.y.cpu().tolist())
        else:
            for input_ids, attention_mask, labels in loader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                labels = labels.to(device)
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
                losses.append(loss.item())
                y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
                y_true.extend(labels.cpu().tolist())
    metrics = compute_classification_metrics(y_true, y_pred)
    metrics["eval_loss"] = float(np.mean(losses)) if losses else 0.0
    return metrics


# ----------------------------- one round -----------------------------------


@dataclass
class _RoundStep:
    """Outputs of steps 1-4 of one round (train+commit, aggregate, verify,
    finalize, install attempt)."""
    agg_result: Any
    outcome: Any
    install: mb.InstallResult
    candidate_delta: dict[str, Any]
    chain_commit_sec: float
    client_updates: list


def _execute_round(
    round_idx: int, *, cfg: dict[str, Any], clients: list[FederatedClient],
    global_state: dict[str, torch.Tensor], active_identity: mb.ActiveModelIdentity,
    model_factory, aggregator, chain, validators: list[Validator], results_dir: str,
    n_clients: int,
    after_client_train: Callable[[FederatedClient], None] | None = None,
) -> _RoundStep:
    """Steps 1-4 of a round, shared by every mode of run().

    after_client_train (full-training mode only) is called after a client's
    local training and exposure write, before its commitment; it may raise
    to stop the round.
    """
    chain_commit_total = 0.0

    # 1) Local training + per-client commit.
    client_updates = []
    print(f"\n[round {round_idx:02d}] training {n_clients} clients ...", flush=True)
    for client in clients:
        local_model = build_model_from_config(cfg)
        try:
            update = client.train_one_round(global_state, local_model, round_idx)
        finally:
            # Batch exposure is written even when a step raised, so failed
            # steps stay on record next to the completed ones.
            with open(os.path.join(results_dir, "batch_exposure.jsonl"), "a") as fh:
                for rec in client.exposure_log:
                    fh.write(json.dumps(rec, sort_keys=True) + "\n")
        if after_client_train is not None:
            after_client_train(client)
        chain_commit_total += client.commit_to_chain(update, chain)
        tag = "*MAL*" if client.is_malicious else "     "
        print(f"  {tag} {client.client_id}  update_hash={update.update_hash[:12]}  "
              f"n={update.num_samples}", flush=True)
        client_updates.append(update)

    # 2) Aggregator commits global model.
    agg_result = aggregator.aggregate(client_updates, round_idx, global_state=global_state)
    candidate_delta = _state_delta(global_state, agg_result.global_state)
    # C3: corrupt only the evidence_hash posted to ModelRegistry (model hash unchanged).
    if cfg["attack"].get("dishonest_evidence", False):
        agg_result.evidence_hash = hashlib.sha256(
            f"fake_evidence_{round_idx}".encode()
        ).hexdigest()
    chain_commit_total += aggregator.commit_to_chain(agg_result, chain)
    if cfg["attack"]["aggregator_dishonest"]:
        print(f"  AGG  posted_hash={agg_result.posted_hash[:12]}  "
              f"actual_hash={agg_result.actual_hash[:12]}  [DISHONEST]", flush=True)
    elif cfg["attack"].get("dishonest_evidence", False):
        print(f"  AGG  global_hash={agg_result.posted_hash[:12]}  "
              f"evidence_hash=FAKE  [DISHONEST_EVIDENCE]", flush=True)
    else:
        print(f"  AGG  global_hash={agg_result.posted_hash[:12]}", flush=True)

    # 3) Validator committee verifies.
    ok_count = 0
    reject_count = 0
    for v in validators:
        verdict = v.verify_round(round_idx, chain)
        chain_commit_total += v.commit_verdict(verdict, chain)
        if verdict.verdict == "OK":
            ok_count += 1
        else:
            reject_count += 1
        print(f"  VAL  {v.validator_id}  -> {verdict.verdict}  ({verdict.reason}, "
              f"weights={verdict.weights_source})", flush=True)

    outcome = chain.finalize_round(round_idx)

    # 4) Install the accepted candidate, or keep the active model.
    # The accepted digest comes from the finalization record; the
    # candidate is loaded into a fresh model and installed only if the
    # loaded state equals it exactly and hashes to that digest.
    install = mb.install_candidate(model_factory, agg_result.global_state, outcome,
                                   active_identity, round_idx)
    return _RoundStep(agg_result, outcome, install, candidate_delta, chain_commit_total,
                      client_updates)


# ------------------------ full_training_v1 driver ---------------------------
# exploratory_protocol_v1: five stages over the full training population, one
# complete epoch per stage, no selection or test data, the installed stage-5
# model as the only result, and a protocol failure (no result) if any stage
# is rejected, not installed or incomplete.

# Common initialisation every full_training_v1 run must start from
# (exploratory_protocol_v1/dry_run/results.json, all five conditions).
FULL_TRAINING_V1_INITIAL_STATE = {
    "state_digest": "61b58318ce73f28fa806f2608a8fece318b54cd0b2fb7a3b90130675d2aeb4dd",
    "raw_state_sha256": "4aaa911ecfe19a58773351603c4d5f7114cd537cdad2fdac1e2bd097db03e0d9",
}

FINAL_CHECKPOINT_NAME = "global_model_final_stage.pt"
FINAL_STAGE_SELECTED_ON = "none_fixed_final_stage"


class FullTrainingProtocolFailure(RuntimeError):
    """A full_training_v1 run stopped without a final-stage result.

    results/protocol_failure.json holds the reason, the attempted stage, the
    candidate and the retained model. No final checkpoint or completion
    record exists for the run.
    """


class IncompleteStageError(RuntimeError):
    """A client's stage was not exactly one complete pass over its rows."""


def _full_training_class_weights(cfg: dict[str, Any], pool: list[dict]) -> torch.Tensor:
    """The declared class weights, checked against N/(K*N_c) over the whole
    training population (never over the view being trained)."""
    from .fgat_v3_federated import V3IntegrationError
    declared = list(cfg["dataset"]["class_weights"])
    k = cfg["dataset"].get("num_classes", 4)
    counts = np.bincount([e["label"] for e in pool], minlength=k)
    expected = [len(pool) / (k * int(c)) for c in counts]
    if declared != expected:
        raise V3IntegrationError(f"dataset.class_weights {declared} are not N/(K*N_c) over the "
                                 f"{len(pool)}-row training population ({expected})")
    return torch.tensor(declared, dtype=torch.float32)


def _check_complete_epoch(client: FederatedClient, stage: int, batch_size: int
                          ) -> dict[str, Any]:
    """Refuse a stage that was not one complete pass over the client's rows.

    Uses the client's own exposure accounting for this stage: every batch
    completed, ceil(n/B) batches, all full except a final partial one, each
    assigned row exactly once, and the round log agreeing.
    """
    log = [r for r in client.exposure_log if r["round"] == stage]
    n = len(client.dataset)
    k = -(-n // batch_size)
    want_sizes = [batch_size] * (k - 1) + [n - batch_size * (k - 1)]
    problems = []
    statuses = Counter(r["status"] for r in log)
    if statuses != Counter({"completed": k}):
        problems.append(f"exposure statuses {dict(statuses)}, expected {k} completed")
    sizes = [r["batch_size"] for r in log]
    if sizes != want_sizes:
        problems.append(f"batch sizes {len(sizes)} batches (last {sizes[-1:]}) differ from "
                        f"{k} batches (last {want_sizes[-1]})")
    seen = Counter(f for r in log for f in (r["function_ids"] or []))
    if seen != Counter(e["function_id"] for e in client.dataset.entries):
        problems.append("rows exposed are not the client's assigned rows exactly once")
    rl = client.round_log[-1] if client.round_log else {}
    if (rl.get("round"), rl.get("optimizer_steps"), rl.get("examples_seen"),
            rl.get("epochs_started"), rl.get("num_samples_committed")) != (stage, k, n, 1, n):
        problems.append(f"round log {rl.get('round')}/{rl.get('optimizer_steps')} steps/"
                        f"{rl.get('examples_seen')} examples/{rl.get('epochs_started')} epochs "
                        f"differs from stage {stage}/{k}/{n}/1")
    if problems:
        raise IncompleteStageError(f"{client.client_id} stage {stage}: " + "; ".join(problems))
    return {"client_id": client.client_id, "rows": n, "batches": k, "last_batch": sizes[-1],
            "statuses": dict(statuses)}


def _save_stage_state(state: dict[str, torch.Tensor], stage_dir: str, stage: int,
                      identity: mb.ActiveModelIdentity) -> dict[str, Any]:
    """Audit copy of the model installed after `stage` (0 = initialisation).

    For replay only: it is not a checkpoint, is never selected and carries no
    provenance sidecar, so load_run_checkpoint_v3 refuses it.
    """
    path = os.path.join(stage_dir, f"stage_{stage:02d}_installed_state.pt")
    if os.path.exists(path):
        raise FileExistsError(path)
    torch.save(state, path)
    rec = {"role": "audit_replay_state_not_a_checkpoint", "stage": stage,
           "path": path, "file_sha256": prov.sha256_file(path),
           "model_state_sha256": identity.state_digest,
           "model_state_raw_sha256": identity.raw_state_sha256,
           "model_accepted_round": identity.accepted_round, "model_origin": identity.origin}
    with open(path + ".audit.json", "w") as f:
        json.dump(rec, f, indent=1)
    return rec


def _run_full_training(
    *, cfg: dict[str, Any], clients: list[FederatedClient],
    global_model: nn.Module, global_state: dict[str, torch.Tensor],
    active_identity: mb.ActiveModelIdentity, model_factory, aggregator, chain,
    validators: list[Validator], results_dir: str, artifact_dir: str, out_root: str,
    run_record: dict[str, Any], run_record_path: str, model_record: dict[str, Any],
    training_graph_ids: list[str], n_clients: int, device: torch.device,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Execute the scheduled stages of a full_training_v1 run.

    Every client of every stage loads the latest installed state and trains
    one complete epoch with a fresh optimizer (FederatedClient.train_one_round);
    the round then goes through the configured aggregator, validators,
    finalization and installation (_execute_round). Nothing is evaluated.
    Returns the completion record after stage `rounds` is installed; raises
    FullTrainingProtocolFailure (after writing protocol_failure.json) if a
    stage is rejected, not installed or incomplete.
    """
    stages = cfg["federated"]["rounds"]
    batch_size = cfg["federated"]["batch_size"]
    stage_dir = os.path.join(results_dir, "stage_states")
    os.makedirs(stage_dir, exist_ok=False)
    initial = active_identity
    install_log: list[dict[str, Any]] = []
    stage_records: list[dict[str, Any]] = []
    audit_states = [_save_stage_state(global_state, stage_dir, 0, active_identity)]

    def _write_run_record() -> None:
        with open(run_record_path, "w") as f:
            json.dump(run_record, f, indent=1)

    def _write_verification_log() -> None:
        with open(os.path.join(results_dir, "verification_log.json"), "w") as f:
            json.dump({"verdicts": [v.__dict__ for v in chain.ledger.verdicts],
                       "outcomes": [o.__dict__ for o in chain.ledger.outcomes]}, f, indent=2)

    def _fail(kind: str, stage: int, reasons: list[str],
              candidate: dict[str, Any] | None) -> None:
        retained = active_identity
        record = {
            "status": "protocol_failure",
            "protocol": "exploratory_protocol_v1",
            "failure_kind": kind,
            "reasons": reasons,
            "attempted_stage": stage,
            "stages_scheduled": stages,
            "stages_completed": len(stage_records),
            "candidate": candidate,
            "retained_model": {
                **retained.as_dict(),
                # The stage whose installed state this is; None means the
                # common initialisation (no stage was ever accepted).
                "originating_stage": retained.accepted_round,
                "is_initialisation": retained.accepted_round is None,
            },
            "retained_model_audit_state": audit_states[-1],
            "final_stage_result": None,
            "final_checkpoint": None,
            "retry": "none (a protocol failure is not retried and no earlier model "
                     "replaces the final-stage result)",
            "initial_model": initial.as_dict(),
            "stage_records": stage_records,
            "model_installation_log": install_log,
            "client_round_logs": {c.client_id: c.round_log for c in clients},
        }
        path = os.path.join(results_dir, "protocol_failure.json")
        with open(path, "w") as f:
            json.dump(record, f, indent=1)
        _write_verification_log()
        run_record["status"] = "protocol_failure"
        run_record["protocol_failure"] = {k: record[k] for k in
                                          ("failure_kind", "reasons", "attempted_stage",
                                           "stages_completed", "candidate", "retained_model")}
        _write_run_record()
        logger.error("PROTOCOL FAILURE at stage %d (%s): %s — retained model %s "
                     "(originating stage %s); no final-stage result", stage, kind,
                     "; ".join(reasons), retained.state_digest[:12], retained.accepted_round)
        raise FullTrainingProtocolFailure(
            f"stage {stage}/{stages} {kind}: {'; '.join(reasons)} (see {path})")

    print()
    print("=" * 78)
    print(f"  full_training_v1 — {cfg['experiment_name']}: {stages} stages, "
          f"{n_clients} client(s), view={cfg['dataset']['training_view']}, no evaluation")
    print("=" * 78, flush=True)
    for stage in range(1, stages + 1):
        # The clients start from the latest installed state (or the common
        # initialisation before stage 1); check it is the identified one.
        mb.check_model_identity(global_model, active_identity)
        if mb.hash_state_dict(global_state) != active_identity.state_digest:
            raise mb.ModelBindingError(f"stage {stage}: global state is not the active model")
        t0 = time.perf_counter()
        exposure: list[dict[str, Any]] = []
        try:
            step = _execute_round(
                stage, cfg=cfg, clients=clients, global_state=global_state,
                active_identity=active_identity, model_factory=model_factory,
                aggregator=aggregator, chain=chain, validators=validators,
                results_dir=results_dir, n_clients=n_clients,
                after_client_train=lambda c: exposure.append(
                    _check_complete_epoch(c, stage, batch_size)))
        except IncompleteStageError as exc:
            _fail("stage_incomplete", stage, [str(exc)], None)
        with open(os.path.join(results_dir, "train_losses.jsonl"), "a") as fh:
            for c in clients:
                losses = [r["loss"] for r in c.batch_losses]
                fh.write(json.dumps({
                    "stage": stage, "client_id": c.client_id, "num_steps": len(losses),
                    "mean_batch_loss": float(np.mean(losses)) if losses else None,
                    "batch_losses": c.batch_losses}, sort_keys=True) + "\n")
        install = step.install
        entry = {
            "attempted_round": stage,
            "candidate_digest": install.candidate_digest,
            "posted_global_hash": step.agg_result.posted_hash,
            "finalized": bool(step.outcome.finalized),
            "num_ok": step.outcome.num_ok, "num_reject": step.outcome.num_reject,
            "accepted_global_hash": install.accepted_digest,
            "installation_status": install.status,
            "installation_reasons": install.reasons,
            "active_model": (install.identity if install.installed
                             else active_identity).as_dict(),
            "candidate_delta_from_previous_active": step.candidate_delta,
            "evidence_status": step.agg_result.evidence_status,
            "posted_evidence_hash": step.agg_result.evidence_hash,
        }
        install_log.append(entry)
        if not install.installed:
            kind = "rejected" if install.status == mb.NOT_FINALIZED else "installation_failed"
            _fail(kind, stage, list(install.reasons) or [install.status], {
                "attempted_stage": stage,
                "candidate_digest": install.candidate_digest,
                "posted_global_hash": step.agg_result.posted_hash,
                "accepted_global_hash": install.accepted_digest,
                "installation_status": install.status,
                "finalized": bool(step.outcome.finalized),
                "num_ok": step.outcome.num_ok, "num_reject": step.outcome.num_reject,
                "client_update_hashes": {u.client_id: u.update_hash
                                         for u in step.client_updates},
            })
        global_model = install.model.to(device)
        global_state = install.state
        active_identity = install.identity
        if active_identity.accepted_round != stage:
            raise mb.ModelBindingError(f"installed identity names round "
                                       f"{active_identity.accepted_round}, not stage {stage}")
        audit_states.append(_save_stage_state(global_state, stage_dir, stage, active_identity))
        rec = {"stage": stage, "installed_model": active_identity.as_dict(),
               "originating_stage": stage, "audit_state": audit_states[-1],
               "client_epochs": exposure, "wallclock_sec": time.perf_counter() - t0,
               "chain_commit_sec": step.chain_commit_sec}
        stage_records.append(rec)
        with open(os.path.join(results_dir, "stage_log.jsonl"), "a") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        print(f"  STAGE {stage}/{stages} INSTALLED  active={active_identity.state_digest[:12]}",
              flush=True)

    # All scheduled stages were installed: the stage-`stages` model is the
    # result. No metric, loss or other criterion is consulted.
    from .fgat_v3_federated import load_run_checkpoint_v3
    final_path = os.path.join(artifact_dir, FINAL_CHECKPOINT_NAME)
    if os.path.exists(final_path):
        raise FileExistsError(final_path)
    sidecar = prov.save_checkpoint(
        global_state, final_path, run_record, training_graph_ids,
        selected_on=FINAL_STAGE_SELECTED_ON,
        extra={"model_state_sha256": active_identity.state_digest,
               "model_state_raw_sha256": active_identity.raw_state_sha256,
               "model_accepted_round": active_identity.accepted_round,
               "model_origin": active_identity.origin,
               "model_init_checkpoint_sha256": active_identity.init_checkpoint_sha256,
               "originating_stage": stages, "stages_scheduled": stages,
               "designation": "installed model after the final scheduled stage; fixed in "
                              "advance, no selection criterion",
               "model_architecture_identity": model_record["architecture_identity"],
               "model_state_schema": model_record["state_schema"]})
    sidecar.pop("training_graph_ids", None)
    # Reload through the v3 loader (sidecar, file hash, architecture, exact
    # state); no inference. The file hash and the state digest stay distinct.
    _, side = load_run_checkpoint_v3(final_path, model_factory)
    if (side["model_state_sha256"], side["model_state_raw_sha256"], side["originating_stage"]) \
            != (active_identity.state_digest, active_identity.raw_state_sha256, stages):
        raise mb.ModelBindingError("final checkpoint does not reload as the stage-5 model")
    final_model = {
        "checkpoint": final_path,
        "checkpoint_file_sha256": sidecar["checkpoint_sha256"],
        "model_state_sha256": active_identity.state_digest,
        "model_state_raw_sha256": active_identity.raw_state_sha256,
        "originating_stage": stages,
        "accepted_round": active_identity.accepted_round,
        "origin": active_identity.origin,
        "selected_on": FINAL_STAGE_SELECTED_ON,
        "reload_verified": True,
    }
    completion = {
        "status": "completed",
        "protocol": "exploratory_protocol_v1",
        "experiment_name": cfg["experiment_name"],
        "population": cfg["dataset"]["population"],
        "training_view": cfg["dataset"]["training_view"],
        "assignment_sha256": run_record["split"].get("assignment_sha256"),
        "stages_scheduled": stages,
        "stages_completed": len(stage_records),
        "final_model": final_model,
        "initial_model": initial.as_dict(),
        "stage_records": stage_records,
        "model_installation_log": install_log,
        "client_round_logs": {c.client_id: c.round_log for c in clients},
        "class_weights": run_record["split"].get("class_weights"),
        "evaluation": "none in this run; exploratory_protocol_v1 §7 evaluates the final-stage "
                      "model separately",
        "model": model_record,
        "confirmatory": run_record["confirmatory"],
        "non_confirmatory_reasons": run_record["non_confirmatory_reasons"],
    }
    _write_verification_log()
    with open(os.path.join(results_dir, "run_completion.json"), "w") as f:
        json.dump(completion, f, indent=1)
    run_record["status"] = "completed"
    run_record["checkpoints"] = {"final_stage": sidecar}
    _write_run_record()
    print(f"  COMPLETED: final-stage model {active_identity.state_digest[:12]} "
          f"(stage {stages}), checkpoint {final_path}", flush=True)
    return completion


# ----------------------------- main loop -----------------------------------


def run(cfg: dict[str, Any]) -> None:
    # Private key must never appear in config files — read from env var.
    cfg["blockchain"]["private_key"] = os.environ.get(
        "PURECHAIN_PRIVATE_KEY",
        cfg["blockchain"].get("private_key", ""),
    )

    _set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    experiment_name = cfg.get("experiment_name", "default")
    out_root = os.path.join(cfg.get("output_root", "outputs"), experiment_name)
    results_dir = os.path.join(out_root, "results")
    figures_dir = os.path.join(out_root, "figures")
    logs_dir = os.path.join(out_root, "logs")
    artifact_dir = os.path.join(results_dir, "artifacts")
    # Both checks run before anything is written so an unsupported mode or a
    # reused experiment name cannot touch an earlier run's artifacts.
    caveats = validate_config(cfg)
    refuse_unimplemented_full_training(cfg)
    refuse_existing_outputs(out_root)
    loader_type = cfg["dataset"].get("loader", "synthetic")
    # The v3 loader is a manifest loader with its own decoding and checks
    # (src/fgat_v3_federated.py); the historical one is unchanged.
    v3_mode = loader_type == "function_graph_manifest_v3"
    manifest_mode = loader_type in ("function_graph_manifest", "function_graph_manifest_v3")
    # exploratory_protocol_v1 full-training mode (validated above; only on the
    # v3 loader). It trains, aggregates, verifies and installs like any v3 run
    # but builds no selection/test data and evaluates nothing (_run_full_training).
    full_training = v3_mode and "population" in cfg["dataset"]
    init_ckpt = cfg.get("federated", {}).get("init_checkpoint", None)
    non_confirmatory: list[str] = []
    init_record: dict[str, Any] | None = None
    split_rec: dict[str, Any] | None = None
    if v3_mode:
        from .fgat_v3_federated import split_record_v3
        split_rec = split_record_v3(cfg["dataset"]["split_dir"])
        if not split_rec["confirmatory_eligible"]:
            non_confirmatory.append("split not confirmatory-eligible: "
                                    + "; ".join(split_rec["readiness_blockers"]))
        if cfg["dataset"].get("subset"):
            non_confirmatory.append("smoke subset of client_train; val and test not opened")
        if full_training:
            # The cap is recorded after the data build (split.step_cap), where
            # the builder has refused any cap below one complete epoch.
            non_confirmatory.append("dataset.population='full_training_v1' "
                                    "(exploratory_protocol_v1): exploratory, not confirmatory")
        elif cfg["federated"].get("max_steps_per_round") is not None:
            non_confirmatory.append("integration smoke: at most "
                                    f"{cfg['federated']['max_steps_per_round']} optimizer steps "
                                    "per client per round")
    elif manifest_mode:
        from .graph_data import split_record
        from .splits import load_split
        split_rec = split_record(cfg["dataset"]["split_dir"])
        if not split_rec["confirmatory_eligible"]:
            non_confirmatory.append("split not confirmatory-eligible: "
                                    + "; ".join(split_rec["readiness_blockers"]))
        if cfg["dataset"].get("subset"):
            non_confirmatory.append("smoke subset of client_train; val and test not used")
    else:
        non_confirmatory.append(f"legacy dataset.loader={loader_type!r} (random split)")
    if init_ckpt:
        # Warm starts are checked before anything is written. A checkpoint
        # without a matching provenance sidecar (every historical checkpoint)
        # is refused unless the config explicitly allows it, and the run is
        # then marked non-confirmatory.
        if v3_mode:
            # modes.validate_config refuses this already; kept as a backstop.
            raise ValueError("function_graph_manifest_v3 does not accept init_checkpoint")
        init_record = {"path": init_ckpt, "sha256": prov.sha256_file(init_ckpt)}
        if manifest_mode:
            permitted = {e["graph_id"] for e in load_split(cfg["dataset"]["split_dir"], "train")}
            try:
                init_record["sidecar"] = prov.verify_warm_start(init_ckpt, split_rec, permitted)
                init_record["sidecar"].pop("training_graph_ids", None)
                init_record["verified"] = True
            except prov.CheckpointProvenanceError as exc:
                if not cfg["federated"].get("allow_unverified_init_checkpoint", False):
                    raise
                init_record.update(verified=False, error=str(exc))
                non_confirmatory.append(f"unverified init checkpoint: {exc}")
        else:
            init_record["verified"] = False
            non_confirmatory.append("init checkpoint not verified (legacy loader)")
    for d in (results_dir, figures_dir, logs_dir, artifact_dir):
        os.makedirs(d, exist_ok=True)

    logger = _setup_logging(os.path.join(logs_dir, "simulation.log"))
    logger.info("Experiment: %s | device: %s", experiment_name, device)
    logger.info("Mode: %s", mode_summary(cfg))
    for caveat in caveats:
        logger.warning("CAVEAT: %s", caveat)

    # Log config with private key masked so it never appears in log files.
    cfg_log = copy.deepcopy(cfg)
    if cfg_log.get("blockchain", {}).get("private_key"):
        cfg_log["blockchain"]["private_key"] = "***"
    logger.info("Configuration:\n%s", yaml.dump(cfg_log, sort_keys=False))

    # Persist config — always write empty string for private_key, not the value.
    cfg_persist = copy.deepcopy(cfg)
    cfg_persist["blockchain"]["private_key"] = ""
    with open(os.path.join(out_root, "config_used.yaml"), "w") as f:
        yaml.safe_dump(cfg_persist, f, sort_keys=False)

    # ---- data --------------------------------------------------------------
    # eval_dataset is evaluated every round and used for lifecycle reports.
    # The legacy loaders evaluate their random test split there; the manifest
    # loader evaluates the selection split (val, or a smoke hold-out from
    # client_train) and touches test once, on the selected model, at the end.
    final_test_dataset = None
    training_graph_ids: list[str] = []
    split_info: dict[str, Any] = {}
    if manifest_mode:
        from .graph_data import make_graph_loader
        if full_training:
            # The frozen full training population, family-atomic ownership,
            # one view per config; train/client_train only. No selection or
            # test set exists, and there is no smoke subset or hold-out.
            from .fgat_v3_federated import (build_v3_full_training_datasets,
                                            full_training_view)
            ds_cfg = cfg["dataset"]
            view, view_client = full_training_view(ds_cfg, ds_cfg["allocation_clients"])
            mdata = build_v3_full_training_datasets(
                split_dir=ds_cfg["split_dir"],
                allocation_clients=ds_cfg["allocation_clients"],
                allocation_seed=ds_cfg["allocation_seed"],
                training_view=view, view_client=view_client,
                expected_assignment_sha256=ds_cfg["assignment_sha256"],
                batch_size=cfg["federated"]["batch_size"],
                max_steps_per_round=cfg["federated"]["max_steps_per_round"],
            )
            if len(mdata["clients"]) != cfg["clients"]["num_clients"] or \
                    mdata["selection"] is not None or mdata["test"] is not None:
                raise RuntimeError("full-training build does not match the configuration")
        elif v3_mode:
            # Grouped (family_id + evidence unit) deterministic partition;
            # clients.data_split, partition_seed and dirichlet_alpha do not apply.
            from .fgat_v3_federated import build_v3_federated_datasets
            mdata = build_v3_federated_datasets(
                split_dir=cfg["dataset"]["split_dir"],
                num_clients=cfg["clients"]["num_clients"],
                size_fractions=cfg["clients"].get("size_fractions"),
                selection_split=cfg["dataset"].get("selection_split", "val"),
                load_test=cfg["dataset"].get("evaluate_test", True),
                subset=cfg["dataset"].get("subset"),
            )
        else:
            from .graph_data import build_manifest_federated_datasets
            mdata = build_manifest_federated_datasets(
                split_dir=cfg["dataset"]["split_dir"],
                num_clients=cfg["clients"]["num_clients"],
                split=cfg["clients"]["data_split"],
                partition_seed=cfg["clients"].get("partition_seed", cfg["seed"]),
                alpha=cfg["clients"].get("dirichlet_alpha", 0.5),
                size_fractions=cfg["clients"].get("size_fractions"),
                selection_split=cfg["dataset"].get("selection_split", "val"),
                load_test=cfg["dataset"].get("evaluate_test", True),
                subset=cfg["dataset"].get("subset"),
            )
        client_datasets = mdata["clients"]
        test_dataset = mdata["selection"]
        final_test_dataset = mdata["test"]
        training_graph_ids = mdata["training_graph_ids"]
        split_info = mdata["info"]
        eval_split = split_info["selection_split"]
        if full_training:
            test_loader = None
            bs = cfg["federated"]["batch_size"]
            longest = max(-(-len(d) // bs) for d in client_datasets)
            split_info["step_cap"] = {
                "max_steps_per_round": cfg["federated"]["max_steps_per_round"],
                "longest_epoch_batches": longest,
                "binding": cfg["federated"]["max_steps_per_round"] < longest,
                "note": "cap covers one complete epoch of every client; it does not bind",
            }
        else:
            test_loader = make_graph_loader(
                test_dataset, batch_size=cfg["federated"]["batch_size"], shuffle=False
            )
        cw_cfg = cfg["dataset"].get("class_weights")
        if full_training:
            # One global vector for every condition and client (never
            # recomputed from a client's or a view's rows).
            cw = _full_training_class_weights(cfg, mdata["pool"])
            split_info["class_weights_basis"] = (
                "declared; equals N/(K*N_c) over the full training population; the same "
                "vector for every client and condition")
        elif cw_cfg == "balanced_client_train":
            # n / (K * n_c) over the union of the client partitions.
            counts = np.bincount([e["label"] for ds in client_datasets for e in ds.entries],
                                 minlength=cfg["dataset"]["num_classes"]).astype(np.float64)
            if (counts == 0).any():
                raise ValueError(f"class_weights=balanced_client_train: empty class in {counts}")
            cw = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)
        elif cw_cfg is None:
            cw = None
        else:
            cw = torch.tensor(cw_cfg, dtype=torch.float32)
        split_info["class_weights"] = cw.tolist() if cw is not None else None
        model_type = "gat"
    elif loader_type == "smartbugs_graph":
        from .graph_data import build_graph_federated_datasets, make_graph_loader
        client_datasets, test_dataset = build_graph_federated_datasets(
            num_clients=cfg["clients"]["num_clients"],
            split=cfg["clients"]["data_split"],
            seed=cfg["seed"],
            alpha=cfg["clients"].get("dirichlet_alpha", 0.1),
        )
        test_loader = make_graph_loader(
            test_dataset, batch_size=cfg["federated"]["batch_size"], shuffle=False
        )
        cw = None
        model_type = "gat"
    elif loader_type == "smartbugs_function_graph":
        from .graph_data import build_function_graph_federated_datasets, make_graph_loader
        client_datasets, test_dataset = build_function_graph_federated_datasets(
            num_clients=cfg["clients"]["num_clients"],
            split=cfg["clients"]["data_split"],
            seed=cfg["seed"],
            alpha=cfg["clients"].get("dirichlet_alpha", 0.5),
        )
        test_loader = make_graph_loader(
            test_dataset, batch_size=cfg["federated"]["batch_size"], shuffle=False
        )
        # Class weights matching centralized FunctionGAT training
        cw = torch.tensor([0.585, 3.304, 0.6042, 3.0036], dtype=torch.float32)
        model_type = "gat"
    elif loader_type == "smartbugs":
        client_datasets, test_dataset = build_federated_datasets_smartbugs(
            num_clients=cfg["clients"]["num_clients"],
            split=cfg["clients"]["data_split"],
            seed=cfg["seed"],
        )
        with open("data/smartbugs_dataset.json") as _f:
            _meta = json.load(_f)
        cw = torch.tensor(_meta["class_weights"], dtype=torch.float32)
        test_loader = make_loader(
            test_dataset, batch_size=cfg["federated"]["batch_size"], shuffle=False
        )
        model_type = "transformer"
    else:
        client_datasets, test_dataset = build_federated_datasets(
            num_clients=cfg["clients"]["num_clients"],
            samples_per_client=cfg["dataset"]["samples_per_client"],
            test_samples=cfg["dataset"]["test_samples"],
            max_seq_len=cfg["dataset"]["max_seq_len"],
            split=cfg["clients"]["data_split"],
            seed=cfg["seed"],
        )
        test_loader = make_loader(
            test_dataset, batch_size=cfg["federated"]["batch_size"], shuffle=False
        )
        cw = None
        model_type = "transformer"

    if not manifest_mode:
        eval_split = "test"

    run_record: dict[str, Any] = {
        "experiment_name": experiment_name,
        **({"execution_mode": "full_training_v1_fixed_final_stage", "status": "running"}
           if full_training else {}),
        "confirmatory": not non_confirmatory,
        "non_confirmatory_reasons": non_confirmatory,
        "seed": cfg["seed"],
        "partition_seed": split_info.get("partition_seed"),
        "per_round_eval_split": eval_split,
        "split": {**(split_rec or {}), **split_info},
        "init_checkpoint": init_record,
        "config_resolved": prov.redact_config(cfg),
        "environment": prov.environment_versions(),
        "source": prov.source_snapshot(),
    }
    run_record_path = os.path.join(out_root, "run_provenance.json")
    with open(run_record_path, "w") as f:
        json.dump(run_record, f, indent=1)
    logger.info("Run provenance: %s (confirmatory=%s; %s)", run_record_path,
                run_record["confirmatory"], "; ".join(non_confirmatory) or "-")

    # ---- malicious-client selection ---------------------------------------
    n_clients = cfg["clients"]["num_clients"]
    n_malicious = 0
    malicious_ids: set[str] = set()
    if cfg["attack"]["client_attack_enabled"]:
        n_malicious = int(round(n_clients * cfg["attack"]["malicious_ratio"]))
        malicious_ids = {f"client_{i:02d}" for i in range(n_malicious)}
    logger.info("Malicious clients: %s", sorted(malicious_ids) if malicious_ids else "none")

    # ---- clients -----------------------------------------------------------
    clients: list[FederatedClient] = []
    for i, ds in enumerate(client_datasets):
        cid = f"client_{i:02d}"
        clients.append(
            FederatedClient(
                client_id=cid,
                dataset=ds,
                local_epochs=cfg["federated"]["local_epochs"],
                batch_size=cfg["federated"]["batch_size"],
                learning_rate=cfg["federated"]["learning_rate"],
                device=device,
                is_malicious=(cid in malicious_ids),
                attack_type=cfg["attack"]["attack_type"],
                dp_enabled=cfg["privacy"]["dp_enabled"],
                dp_clip_norm=cfg["privacy"]["clip_norm"],
                dp_noise_sigma=cfg["privacy"]["noise_sigma"],
                dp_mechanism=cfg["privacy"].get("dp_mechanism", "legacy_batch_clip"),
                artifact_dir=artifact_dir,
                class_weights=cw,
                model_type=model_type,
                secagg_enabled=cfg["privacy"].get("secagg_enabled", False),
                num_clients=n_clients,
                secagg_seed=cfg.get("seed", 42),
            )
        )
        clients[-1].fedprox_mu = cfg.get("federated", {}).get("fedprox_mu", 0.0)
        clients[-1].max_steps_per_round = cfg.get("federated", {}).get("max_steps_per_round")

    # ---- model + aggregator + validators + chain --------------------------
    def model_factory() -> nn.Module:
        return build_model_from_config(cfg)

    global_model = model_factory().to(device)
    # Trusted evidence policy: from the validated config (v3 loader) and the
    # model class, which must agree; aggregator and validators get it from
    # here, never from client metadata.
    evidence_policy = policy_for_run(global_model, v3_mode)
    model_record: dict[str, Any] | None = None
    if v3_mode:
        # Refuse a state FedAvg cannot hold exactly (buffers, non-float32).
        from .fgat_v3_federated import check_federated_state_schema
        model_record = {"architecture_identity": global_model.identity(),
                        "state_schema": check_federated_state_schema(global_model),
                        "evidence_status": model_evidence_status(global_model),
                        "evidence_policy": evidence_policy.name}
        run_record["model"] = model_record
        with open(run_record_path, "w") as f:
            json.dump(run_record, f, indent=1)
        logger.info("Model: %s", model_record)
    if init_ckpt:
        ckpt = torch.load(init_ckpt, weights_only=True)
        global_model.load_state_dict(ckpt)
        # Audit-only: load_state_dict casts into the model's dtypes (e.g. a
        # float32 num_batches_tracked into int64). The cast is recorded and
        # the run marked non-confirmatory; the warm start is not refused.
        init_mismatch = mb.compare_states_exact(
            {k: v for k, v in ckpt.items()}, mb.snapshot_state(global_model.state_dict()))
        init_record["loaded_state_equals_checkpoint_state"] = not init_mismatch
        if init_mismatch:
            init_record["loaded_state_differences"] = init_mismatch[:10]
            non_confirmatory.append("init checkpoint state changed on load: "
                                    + "; ".join(init_mismatch[:3]))
            run_record["confirmatory"] = False
            logger.warning("Init checkpoint state changed on load: %s", init_mismatch[:3])
        logger.info("Loaded init checkpoint: %s (verified=%s)", init_ckpt,
                    init_record["verified"])
    global_state = mb.snapshot_state(global_model.state_dict())
    # Identity of the installed model. Before any round is accepted it names
    # the initialisation (random or checkpoint file sha), never a round.
    active_identity = mb.initial_identity(
        global_state, init_record["sha256"] if init_ckpt else None)
    if init_ckpt:
        init_record["model_state_sha256"] = active_identity.state_digest
        init_record["model_state_raw_sha256"] = active_identity.raw_state_sha256
    logger.info("Initial model identity: %s", active_identity.as_dict())
    if full_training:
        got = {"state_digest": active_identity.state_digest,
               "raw_state_sha256": active_identity.raw_state_sha256}
        run_record["initial_model"] = {**active_identity.as_dict(),
                                       "equals_protocol_initialisation":
                                           got == FULL_TRAINING_V1_INITIAL_STATE}
        with open(run_record_path, "w") as f:
            json.dump(run_record, f, indent=1)
        if got != FULL_TRAINING_V1_INITIAL_STATE:
            run_record["status"] = "refused_initialisation_mismatch"
            with open(run_record_path, "w") as f:
                json.dump(run_record, f, indent=1)
            raise RuntimeError(f"initial model {got} is not the common initialisation "
                               f"{FULL_TRAINING_V1_INITIAL_STATE} of exploratory_protocol_v1")

    agg_rule = cfg.get("aggregation", {}).get("rule", "fedavg")
    f_byz = cfg.get("aggregation", {}).get("f", 1)
    if agg_rule == "fltrust":
        if model_type == "gat":
            root_ds = [client_datasets[0][i] for i in range(min(50, len(client_datasets[0])))]
        else:
            root_ds = Subset(client_datasets[0], list(range(min(50, len(client_datasets[0])))))
        root_model = build_model_from_config(cfg)
        aggregator = FLTrustAggregator(
            root_dataset=root_ds,
            root_model=root_model,
            device=device,
            model_type=model_type,
        )
    elif agg_rule == "krum":
        aggregator = KrumAggregator(f=f_byz)
    else:
        aggregator = FedAvgAggregator(
            dishonest=cfg["attack"]["aggregator_dishonest"],
            secagg_prescaled=cfg["privacy"].get("secagg_enabled", False),
            evidence_policy=evidence_policy,
        )

    backend = cfg["blockchain"].get("backend", "mock")
    if backend == "purechain":
        from .purechain_adapter import PureChainAdapter
        chain = PureChainAdapter(
            network=cfg["blockchain"].get("network", "testnet"),
            private_key=cfg["blockchain"].get("private_key", ""),
            quorum=cfg["blockchain"]["quorum"],
        )
        chain.deploy(force_redeploy=cfg["blockchain"].get("force_redeploy", False))
        logger.info(
            "PureChain adapter deployed. Contracts: %s",
            {k: v.address for k, v in chain.contracts.items()},
        )
    elif backend == "ethereum_local":
        from .ethereum_adapter import EthereumAdapter
        chain = EthereumAdapter(quorum=cfg["blockchain"]["quorum"])
        chain.deploy()
        logger.info(
            "Ethereum local (PyEVM) adapter deployed. Contracts: %s",
            {k: v.address for k, v in chain.contracts.items()},
        )
    elif backend == "sepolia":
        from .sepolia_adapter import SepoliaAdapter
        chain = SepoliaAdapter(
            private_key=cfg["blockchain"].get("private_key", ""),
            quorum=cfg["blockchain"]["quorum"],
            rpc_url=cfg["blockchain"].get("rpc_url"),
        )
        chain.deploy(force_redeploy=cfg["blockchain"].get("force_redeploy", False))
        logger.info(
            "Sepolia adapter deployed. Contracts: %s",
            {k: v.address for k, v in chain.contracts.items()},
        )
    else:
        chain = MockPureChain(
            ledger_path=os.path.join(results_dir, cfg["blockchain"]["ledger_filename"]),
            num_validators=cfg["blockchain"]["num_validators"],
            quorum=cfg["blockchain"]["quorum"],
        )
    validators = [
        Validator(
            validator_id=f"validator_{i:02d}",
            artifact_dir=artifact_dir,
            krum_f=f_byz,
            require_metadata=True,
            evidence_policy=evidence_policy,
        )
        for i in range(cfg["blockchain"]["num_validators"])
    ]

    if full_training:
        # No lifecycle store, lifecycle inference, per-round evaluation,
        # selection or test evaluation exist in this mode.
        _run_full_training(
            cfg=cfg, clients=clients, global_model=global_model, global_state=global_state,
            active_identity=active_identity, model_factory=model_factory,
            aggregator=aggregator, chain=chain, validators=validators,
            results_dir=results_dir, artifact_dir=artifact_dir, out_root=out_root,
            run_record=run_record, run_record_path=run_record_path,
            model_record=model_record, training_graph_ids=training_graph_ids,
            n_clients=n_clients, device=device, logger=logger)
        return

    # ---- vulnerability lifecycle ------------------------------------------
    # Entries are verified against the chain's finalization records, and
    # their quorum is taken from there (src/lifecycle.py).
    # v3: submissions are also checked against the trusted prediction schema
    # (class range, probability vector, argmax) before anything is stored.
    lifecycle = MockLifecycleChain(
        os.path.join(results_dir, "vuln_lifecycle.json"), finalization_source=chain,
        prediction_schema=V3_PREDICTION_SCHEMA if v3_mode else None,
    )
    lc_n = len(test_dataset) if manifest_mode else max(1, len(test_dataset) // 5)
    source_index = None
    if v3_mode:
        from .fgat_v3_federated import SourceIndex
        from . import graph_v3 as G3
        source_index = SourceIndex()
    lc_indices = list(range(lc_n))
    if model_type == "gat":
        from .graph_data import make_graph_loader
        lifecycle_test_loader = make_graph_loader(
            Subset(test_dataset, lc_indices),
            batch_size=cfg["federated"]["batch_size"],
            shuffle=False,
        )
    else:
        lifecycle_test_loader = make_loader(
            Subset(test_dataset, lc_indices),
            batch_size=cfg["federated"]["batch_size"],
            shuffle=False,
        )

    # ---- streaming CSV header ---------------------------------------------
    csv_path = os.path.join(results_dir, "round_metrics.csv")
    csv_fields = [
        "round", "accuracy", "precision_macro", "recall_macro", "f1_macro", "mcc",
        "eval_loss", "global_hash_actual", "global_hash_posted", "evidence_hash",
        "finalized", "num_ok", "num_reject", "round_wallclock_sec", "chain_commit_sec",
        "lifecycle_reported", "lifecycle_verified", "eval_split",
        # Model-binding repair. "round" is the attempted round and
        # global_hash_actual its candidate digest; the evaluated model is the
        # active one, identified below.
        "accepted_global_hash", "installation_status", "installation_reason",
        "active_model_digest", "active_model_raw_sha256", "active_model_accepted_round",
        "active_model_origin", "lifecycle_failed",
    ]
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(csv_fields)

    # ---- federated rounds -------------------------------------------------
    print()
    print("=" * 78)
    print(f"  Verifiable FL-SCVD on PureChain — experiment: {experiment_name}")
    print(f"  rounds={cfg['federated']['rounds']}  clients={n_clients}  "
          f"split={cfg['clients']['data_split']}  device={device}")
    print(f"  dp={cfg['privacy']['dp_enabled']}  client_attack="
          f"{cfg['attack']['client_attack_enabled']}  agg_dishonest="
          f"{cfg['attack']['aggregator_dishonest']}")
    print("=" * 78, flush=True)

    lifecycle_failures = 0
    installation_failures = 0
    install_log: list[dict[str, Any]] = []
    best = {"round": active_identity.accepted_round, "attempted_round": 0,
            "identity": active_identity, "f1_macro": -1.0,
            "state": copy.deepcopy(global_state)}
    for round_idx in range(1, cfg["federated"]["rounds"] + 1):
        round_t0 = time.perf_counter()

        step = _execute_round(
            round_idx, cfg=cfg, clients=clients, global_state=global_state,
            active_identity=active_identity, model_factory=model_factory,
            aggregator=aggregator, chain=chain, validators=validators,
            results_dir=results_dir, n_clients=n_clients)
        agg_result, outcome, install = step.agg_result, step.outcome, step.install
        candidate_delta = step.candidate_delta
        chain_commit_total = step.chain_commit_sec
        if install.installed:
            global_model = install.model.to(device)
            global_state = install.state
            active_identity = install.identity
            print(f"  CHAIN round {round_idx} FINALIZED + INSTALLED  "
                  f"({outcome.num_ok} ok / {outcome.num_reject} reject)  "
                  f"active={active_identity.state_digest[:12]}", flush=True)
        else:
            if install.status == mb.FAILED:
                installation_failures += 1
                logger.error("Round %d: finalized candidate %s NOT installed: %s",
                             round_idx, install.candidate_digest[:12], install.reasons)
            print(f"  CHAIN round {round_idx} {install.status.upper()}  "
                  f"({outcome.num_ok} ok / {outcome.num_reject} reject) "
                  f"— keeping active model {active_identity.state_digest[:12]} "
                  f"(accepted_round={active_identity.accepted_round}, "
                  f"origin={active_identity.origin})  {'; '.join(install.reasons)}",
                  flush=True)
        install_log.append({
            "attempted_round": round_idx,
            "candidate_digest": install.candidate_digest,
            "finalized": bool(outcome.finalized),
            "accepted_global_hash": install.accepted_digest,
            "installation_status": install.status,
            "installation_reasons": install.reasons,
            "active_model": active_identity.as_dict(),
            "candidate_delta_from_previous_active": candidate_delta,
            "evidence_status": agg_result.evidence_status,
            "posted_evidence_hash": agg_result.evidence_hash,
        })

        # 5) Evaluate the active model on the per-round split.
        with mb.bound_inference(global_model, active_identity):
            eval_metrics = _evaluate(global_model, test_loader, device, model_type)
        round_wall = time.perf_counter() - round_t0
        if eval_metrics["f1_macro"] > best["f1_macro"]:
            best = {"round": active_identity.accepted_round, "attempted_round": round_idx,
                    "identity": active_identity, "f1_macro": eval_metrics["f1_macro"],
                    "state": copy.deepcopy(global_state)}

        print(
            f"  EVAL[{eval_split}] acc={eval_metrics['accuracy']:.4f}  "
            f"f1={eval_metrics['f1_macro']:.4f}  "
            f"loss={eval_metrics['eval_loss']:.4f}  "
            f"wall={round_wall:.2f}s  chain={chain_commit_total*1000:.1f}ms",
            flush=True,
        )

        # 6) Lifecycle — run inference on lifecycle subset, report+verify hits.
        # Only after this round's candidate was installed. Each entry binds
        # the contract source, the function, the installed model (digest =
        # the finalization record's accepted digest, round = its accepted
        # round) and a per-prediction evidence record. Records are built
        # inside a bound_inference section and submitted only after the
        # model state is re-checked on exit. VERIFIED means the lifecycle
        # store found a matching finalization record (src/lifecycle.py).
        lc_reported = 0
        lc_verified = 0
        lc_failed = 0
        if install.installed:
            model_hash = active_identity.state_digest
            pending: list[dict[str, Any]] = []

            def _report(idx: int, pred_class: int, probs_row, graph_hash: str,
                        evidence: dict | None, data_function_id: str | None = None) -> None:
                nonlocal lc_failed
                entry = getattr(test_dataset, "entries", None)
                entry = entry[idx] if entry is not None else {}
                stem = entry.get("contract_stem", "")
                ev_status = model_evidence_status(global_model) if model_type == "gat" else None
                if v3_mode:
                    # The batched graph must be the manifest entry it is
                    # reported as: same function id and same typed model input.
                    function_id = entry["function_id"]
                    problems = []
                    if data_function_id != function_id:
                        problems.append(f"batched graph carries {data_function_id!r}")
                    if graph_hash != entry["model_input_sha256"]:
                        problems.append(f"model input {graph_hash[:12]} != manifest "
                                        f"{entry['model_input_sha256'][:12]}")
                    source_hash, why = source_index.resolve(function_id, entry["source_sha256"])
                    if why:
                        problems.append(why)
                    if problems:
                        lc_failed += 1
                        logger.warning("Lifecycle round %d %s: %s", round_idx, function_id,
                                       "; ".join(problems))
                        return
                    graph_identity = {
                        "representation": G3.REPRESENTATION_VERSION,
                        "model_input_sha256": graph_hash,
                        "graph_file_sha256": entry["graph_file_sha256"],
                        "model_architecture_identity_sha256":
                            model_record["architecture_identity"]["identity_sha256"],
                    }
                elif manifest_mode:
                    # Manifest entries carry the hash of the source file the
                    # graph was parsed from and the full graph content hash
                    # (checked at load time).
                    function_id = entry["graph_id"]
                    source_hash = entry.get("source_sha256", "")
                    graph_identity = {"graph_content_sha256": entry["content_sha256"]}
                else:
                    function_id = (
                        os.path.splitext(os.path.basename(entry["path"]))[0]
                        if "path" in entry else f"test_index_{idx}"
                    )
                    source_hash = (
                        contract_source_hash(stem, entry.get("original_label")) if stem else ""
                    )
                    graph_identity = {"input_sha256": graph_hash}
                if not source_hash:
                    # A node-feature or token hash is not a contract source
                    # hash, so an unresolved source is a lifecycle failure.
                    lc_failed += 1
                    logger.warning("Lifecycle round %d %s: contract source unresolved",
                                   round_idx, function_id)
                    return
                record = prediction_evidence_record(
                    function_id, active_identity.accepted_round, model_hash, pred_class,
                    probs_row.tolist(), evidence, model_identity=active_identity.as_dict(),
                    evidence_status=ev_status,
                )
                record.update(graph_identity)
                record["contract_source_sha256"] = source_hash
                pending.append(dict(
                    contract_hash=source_hash,
                    vuln_class=pred_class,
                    evidence_hash=agg_result.evidence_hash,
                    round_=active_identity.accepted_round,
                    confidence=float(probs_row[pred_class]) * 100.0,
                    function_id=function_id,
                    model_hash=model_hash,
                    contract_version_hash=source_hash,
                    prediction_evidence_hash=hash_prediction_evidence(record),
                    prediction_record=record,
                ))

            try:
                with mb.bound_inference(global_model, active_identity):
                    offset = 0
                    if model_type == "gat":
                        for batch in lifecycle_test_loader:
                            batch = batch.to(device)
                            logits, _ = graph_forward(global_model, batch)
                            probs = torch.softmax(logits, dim=-1).cpu()
                            preds = probs.argmax(dim=-1)
                            graphs = batch.to_data_list()
                            for g, data in enumerate(graphs):
                                pred_class = int(preds[g].item())
                                if not _lifecycle_reportable(
                                        pred_class, float(probs[g, pred_class]) * 100.0):
                                    continue
                                if v3_mode:
                                    # No node evidence exists; nothing is computed or substituted.
                                    _report(lc_indices[offset + g], pred_class, probs[g],
                                            G3.model_input_hash(data), None,
                                            data_function_id=getattr(data, "function_id", None))
                                    continue
                                # Single-graph pass: the batched evidence mixes graphs.
                                _, evidence = global_model(
                                    data.x, data.edge_index,
                                    torch.zeros(data.num_nodes, dtype=torch.long, device=device),
                                )
                                graph_hash = hashlib.sha256(
                                    data.x.cpu().numpy().tobytes()
                                ).hexdigest()
                                _report(lc_indices[offset + g], pred_class, probs[g],
                                        graph_hash, evidence or None)
                            offset += len(graphs)
                    else:
                        for input_ids, attention_mask, _labels in lifecycle_test_loader:
                            input_ids = input_ids.to(device)
                            attention_mask = attention_mask.to(device)
                            logits = global_model(input_ids, attention_mask)
                            probs = torch.softmax(logits, dim=-1).cpu()
                            preds = probs.argmax(dim=-1)
                            for i in range(input_ids.size(0)):
                                pred_class = int(preds[i].item())
                                if not _lifecycle_reportable(
                                        pred_class, float(probs[i, pred_class]) * 100.0):
                                    continue
                                graph_hash = hashlib.sha256(
                                    input_ids[i].cpu().numpy().tobytes()
                                ).hexdigest()
                                _report(lc_indices[offset + i], pred_class, probs[i],
                                        graph_hash, None)
                            offset += input_ids.size(0)
            except mb.ModelBindingError as exc:
                # The state changed during inference: drop every record.
                lc_failed += len(pending)
                logger.error("Round %d: model state changed during lifecycle inference; "
                             "%d predictions discarded: %s", round_idx, len(pending), exc)
                pending = []
            for item in pending:
                try:
                    entry_id = lifecycle.report_vuln(**item)
                    lc_reported += 1
                    if v3_mode:
                        # The record is kept so prediction_evidence_hash can be
                        # re-derived later; the entry stores only the digest.
                        with open(os.path.join(results_dir, "prediction_records.jsonl"),
                                  "a") as f:
                            f.write(json.dumps({
                                "entry_id": entry_id, "attempted_round": round_idx,
                                "prediction_evidence_hash": item["prediction_evidence_hash"],
                                "record": item["prediction_record"]}, sort_keys=True) + "\n")
                    lifecycle.verify_vuln(entry_id)
                    lc_verified += 1
                except (ValueError, KeyError) as exc:
                    lc_failed += 1
                    logger.warning("Lifecycle round %d %s: %s", round_idx,
                                   item["function_id"], exc)
            lifecycle_failures += lc_failed
            logger.info(
                "Lifecycle round %d: reported=%d  verified=%d  failed=%d",
                round_idx, lc_reported, lc_verified, lc_failed,
            )

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([
                round_idx,
                f"{eval_metrics['accuracy']:.6f}",
                f"{eval_metrics['precision_macro']:.6f}",
                f"{eval_metrics['recall_macro']:.6f}",
                f"{eval_metrics['f1_macro']:.6f}",
                f"{eval_metrics['mcc']:.6f}",
                f"{eval_metrics['eval_loss']:.6f}",
                agg_result.actual_hash,
                agg_result.posted_hash,
                agg_result.evidence_hash,
                str(outcome.finalized),
                outcome.num_ok,
                outcome.num_reject,
                f"{round_wall:.4f}",
                f"{chain_commit_total:.6f}",
                lc_reported,
                lc_verified,
                eval_split,
                outcome.accepted_global_hash or "",
                install.status,
                "; ".join(install.reasons),
                active_identity.state_digest,
                active_identity.raw_state_sha256,
                "" if active_identity.accepted_round is None else active_identity.accepted_round,
                active_identity.origin,
                lc_failed,
            ])

    # ---- summary + plots --------------------------------------------------
    # Save the exact global state used during training so eval scripts can
    # load it directly instead of reconstructing from client checkpoints.
    if installation_failures:
        # E.g. every round of a BatchNorm model: FedAvg returns a float32
        # num_batches_tracked the model cannot hold, so nothing is installed.
        non_confirmatory.append(f"{installation_failures} finalized round(s) not installed "
                                "(loaded state differed from the accepted candidate)")
        run_record["confirmatory"] = False

    # checkpoint_sha256 (sidecar) is the file hash and depends on the file
    # name; model_state_* identify the tensors. They are kept apart.
    def _state_identity(identity: mb.ActiveModelIdentity) -> dict[str, Any]:
        return {"model_state_sha256": identity.state_digest,
                "model_state_raw_sha256": identity.raw_state_sha256,
                "model_accepted_round": identity.accepted_round,
                "model_origin": identity.origin,
                "model_init_checkpoint_sha256": identity.init_checkpoint_sha256}

    final_path = os.path.join(artifact_dir, "global_model_final.pt")
    arch_extra = ({"model_architecture_identity": model_record["architecture_identity"],
                   "model_state_schema": model_record["state_schema"]} if v3_mode else {})
    if manifest_mode:
        checkpoints = {
            "final": prov.save_checkpoint(global_state, final_path, run_record,
                                          training_graph_ids, selected_on="none_last_round",
                                          extra={**_state_identity(active_identity),
                                                 **arch_extra}),
            "selected": prov.save_checkpoint(
                best["state"], os.path.join(artifact_dir, "global_model_selected.pt"),
                run_record, training_graph_ids, selected_on=eval_split,
                extra={"selected_round": best["round"],
                       "selected_at_attempted_round": best["attempted_round"],
                       "selection_f1_macro": best["f1_macro"],
                       **_state_identity(best["identity"]), **arch_extra}),
        }
        for c in checkpoints.values():
            c.pop("training_graph_ids", None)
        run_record["checkpoints"] = checkpoints
    else:
        torch.save(global_state, final_path)
        with open(final_path + ".model_identity.json", "w") as f:
            json.dump({"checkpoint": final_path,
                       "checkpoint_sha256": prov.sha256_file(final_path),
                       **_state_identity(active_identity)}, f, indent=1)

    with mb.bound_inference(global_model, active_identity):
        selection_final = _evaluate(global_model, test_loader, device, model_type)
    checkpoint_reload: dict[str, Any] = {}
    if v3_mode:
        # Reload both checkpoints through the v3 loader (sidecar, file hash,
        # architecture identity, exact state) and re-evaluate the selected one
        # on the selection split under bound inference.
        from .fgat_v3_federated import load_run_checkpoint_v3
        reloaded = {}
        for name, c in checkpoints.items():
            m, side = load_run_checkpoint_v3(c["checkpoint"], model_factory)
            reloaded[name] = m.to(device)
            checkpoint_reload[name] = {
                "checkpoint_sha256": side["checkpoint_sha256"],
                "model_state_sha256": side["model_state_sha256"],
                "model_state_raw_sha256": side["model_state_raw_sha256"],
                "architecture_identity_sha256":
                    side["model_architecture_identity"]["identity_sha256"]}
        with mb.bound_inference(reloaded["selected"], best["identity"]):
            sel = _evaluate(reloaded["selected"], test_loader, device, model_type)
        checkpoint_reload["selected"]["selection_f1_macro_reloaded"] = sel["f1_macro"]
        checkpoint_reload["selected"]["equals_recorded_selection_f1"] = \
            sel["f1_macro"] == best["f1_macro"]
        with mb.bound_inference(reloaded["final"], active_identity):
            fin = _evaluate(reloaded["final"], test_loader, device, model_type)
        checkpoint_reload["final"]["equals_last_round_selection_metrics"] = fin == selection_final
    if not manifest_mode:
        final_eval = selection_final
    elif final_test_dataset is not None:
        # The test manifest is evaluated once, on the model selected on val.
        from .graph_data import make_graph_loader
        selected_model, _ = mb.load_exact(model_factory, best["state"])
        selected_model.to(device)
        with mb.bound_inference(selected_model, best["identity"]):
            final_eval = _evaluate(
                selected_model,
                make_graph_loader(final_test_dataset, batch_size=cfg["federated"]["batch_size"],
                                  shuffle=False),
                device, model_type,
            )
    else:
        final_eval = {}
    final = {
        "experiment_name": experiment_name,
        "rounds": cfg["federated"]["rounds"],
        "num_clients": n_clients,
        "split": cfg["clients"]["data_split"],
        "dp_enabled": cfg["privacy"]["dp_enabled"],
        "client_attack_enabled": cfg["attack"]["client_attack_enabled"],
        "aggregator_dishonest": cfg["attack"]["aggregator_dishonest"],
        "aggregation_rule": agg_rule,
        "final_metrics": final_eval,
        "rounds_finalized": sum(1 for o in chain.ledger.outcomes if o.finalized),
        "rounds_rejected": sum(1 for o in chain.ledger.outcomes if not o.finalized),
        "lifecycle_summary": lifecycle.summary(),
        "lifecycle_total_entries": len(lifecycle.entries),
        "lifecycle_failures": lifecycle_failures,
        "installation_failures": installation_failures,
        "rounds_installed": sum(1 for r in install_log
                                if r["installation_status"] == mb.INSTALLED),
        "active_model_final": active_identity.as_dict(),
        "model_installation_log": install_log,
        "mode_summary": mode_summary(cfg),
        "mode_caveats": caveats,
        "per_round_eval_split": eval_split,
        "final_metrics_split": (
            "test" if final_eval else "not_evaluated"
        ),
        "confirmatory": run_record["confirmatory"],
        "non_confirmatory_reasons": non_confirmatory,
    }
    if manifest_mode:
        final.update(
            selected_round=best["round"],
            selected_model_identity=best["identity"].as_dict(),
            selected_at_attempted_round=best["attempted_round"],
            selected_on=eval_split,
            selection_metrics_selected={"f1_macro": best["f1_macro"]},
            selection_metrics_last_round=selection_final,
            skipped_singleton_batches={c.client_id: c.skipped_singleton_batches
                                       for c in clients},
        )
    if v3_mode:
        final.update(
            model=model_record,
            client_round_logs={c.client_id: c.round_log for c in clients},
            checkpoint_reload_checks=checkpoint_reload,
        )
        with open(run_record_path, "w") as f:
            json.dump(run_record, f, indent=1)
    with open(os.path.join(results_dir, "final_metrics.json"), "w") as f:
        json.dump(final, f, indent=2)

    # Persist the verification log as a separate file too.
    with open(os.path.join(results_dir, "verification_log.json"), "w") as f:
        json.dump(
            {
                "verdicts": [v.__dict__ for v in chain.ledger.verdicts],
                "outcomes": [o.__dict__ for o in chain.ledger.outcomes],
            },
            f,
            indent=2,
        )

    generate_plots(results_dir=results_dir, figures_dir=figures_dir)

    print()
    print("=" * 78)
    print("  Final metrics:")
    for k, v in final_eval.items():
        print(f"    {k:>20s}: {v:.4f}")
    print(f"  Rounds finalized: {final['rounds_finalized']} / "
          f"{cfg['federated']['rounds']}")
    print(f"  Rounds rejected:  {final['rounds_rejected']} / "
          f"{cfg['federated']['rounds']}")
    print(f"  Outputs in: {out_root}")
    print("=" * 78)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verifiable FL-SCVD on PureChain (mock)")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--experiment-name", default=None)
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--num-clients", type=int, default=None)
    p.add_argument("--split", choices=["iid", "non_iid"], default=None)
    p.add_argument("--dp-enabled", default=None)
    p.add_argument("--client-attack-enabled", default=None)
    p.add_argument("--attack-type",
                   choices=["random", "noise", "sign_flip", "label_flip",
                            "model_replacement", "backdoor"],
                   default=None)
    p.add_argument("--malicious-ratio", type=float, default=None)
    p.add_argument("--aggregator-dishonest", default=None)
    p.add_argument("--aggregation-rule", choices=["fedavg", "fltrust", "krum"], default=None)
    p.add_argument("--secagg-enabled", default=None)
    p.add_argument("--dishonest-evidence", default=None,
                   help="Corrupt only the evidence_hash in ModelRegistry (C3 experiment)")
    p.add_argument("--fedprox-mu", type=float, default=None,
                   help="FedProx proximal coefficient (0 = disabled, 0.01 recommended for non-IID)")
    p.add_argument("--clip-norm", type=float, default=None,
                   help="DP gradient clipping norm")
    p.add_argument("--noise-sigma", type=float, default=None,
                   help="DP noise multiplier (noise L2 = sigma * clip_norm)")
    p.add_argument("--blockchain-backend", choices=["mock", "purechain", "ethereum_local", "sepolia"], default=None,
                   help="Override blockchain backend (use mock to skip PureChain)")
    p.add_argument("--dirichlet-alpha", type=float, default=None,
                   help="Dirichlet alpha for non-IID split (lower = more heterogeneous)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = _load_config(args.config)
    cfg = _apply_cli_overrides(cfg, args)
    run(cfg)
