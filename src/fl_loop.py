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
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset

from .aggregator import FedAvgAggregator
from .trust_aggregator import FLTrustAggregator, KrumAggregator
from .client import FederatedClient
from .data import build_federated_datasets, build_federated_datasets_smartbugs, make_loader
from .hashing import hash_state_dict
from .lifecycle import MockLifecycleChain
from .metrics import compute_classification_metrics
from .mock_chain import MockPureChain
from .model import build_model_from_config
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
                logits, _ = model(batch.x, batch.edge_index, batch.batch)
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
    out_root = os.path.join("outputs", experiment_name)
    results_dir = os.path.join(out_root, "results")
    figures_dir = os.path.join(out_root, "figures")
    logs_dir = os.path.join(out_root, "logs")
    artifact_dir = os.path.join(results_dir, "artifacts")
    for d in (results_dir, figures_dir, logs_dir, artifact_dir):
        os.makedirs(d, exist_ok=True)

    logger = _setup_logging(os.path.join(logs_dir, "simulation.log"))
    logger.info("Experiment: %s | device: %s", experiment_name, device)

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
    loader_type = cfg["dataset"].get("loader", "synthetic")
    if loader_type == "smartbugs_graph":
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
                artifact_dir=artifact_dir,
                class_weights=cw,
                model_type=model_type,
                secagg_enabled=cfg["privacy"].get("secagg_enabled", False),
                num_clients=n_clients,
                secagg_seed=cfg.get("seed", 42),
            )
        )
        clients[-1].fedprox_mu = cfg.get("federated", {}).get("fedprox_mu", 0.0)

    # ---- model + aggregator + validators + chain --------------------------
    global_model = build_model_from_config(cfg).to(device)
    init_ckpt = cfg.get("federated", {}).get("init_checkpoint", None)
    if init_ckpt:
        ckpt = torch.load(init_ckpt, weights_only=True)
        global_model.load_state_dict(ckpt)
        logger.info("Loaded init checkpoint: %s", init_ckpt)
    global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    last_finalized_state = copy.deepcopy(global_state)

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
        aggregator = FedAvgAggregator(dishonest=cfg["attack"]["aggregator_dishonest"])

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
        Validator(validator_id=f"validator_{i:02d}", artifact_dir=artifact_dir)
        for i in range(cfg["blockchain"]["num_validators"])
    ]

    # ---- vulnerability lifecycle ------------------------------------------
    lifecycle = MockLifecycleChain(
        os.path.join(results_dir, "vuln_lifecycle.json")
    )
    lc_n = max(1, len(test_dataset) // 5)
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
        "lifecycle_reported", "lifecycle_verified",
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

    for round_idx in range(1, cfg["federated"]["rounds"] + 1):
        round_t0 = time.perf_counter()
        chain_commit_total = 0.0

        # 1) Local training + per-client commit.
        client_updates = []
        print(f"\n[round {round_idx:02d}] training {n_clients} clients ...", flush=True)
        for client in clients:
            local_model = build_model_from_config(cfg)
            update = client.train_one_round(global_state, local_model, round_idx)
            chain_commit_total += client.commit_to_chain(update, chain)
            tag = "*MAL*" if client.is_malicious else "     "
            print(f"  {tag} {client.client_id}  update_hash={update.update_hash[:12]}  "
                  f"n={update.num_samples}", flush=True)
            client_updates.append(update)

        # 2) Aggregator commits global model.
        agg_result = aggregator.aggregate(client_updates, round_idx, global_state=global_state)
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
            print(f"  VAL  {v.validator_id}  -> {verdict.verdict}  ({verdict.reason})",
                  flush=True)

        outcome = chain.finalize_round(round_idx)

        # 4) Apply (or reject) the new global model.
        if outcome.finalized:
            global_state = agg_result.global_state
            last_finalized_state = copy.deepcopy(global_state)
            print(f"  CHAIN round {round_idx} FINALIZED  "
                  f"({outcome.num_ok} ok / {outcome.num_reject} reject)", flush=True)
        else:
            global_state = last_finalized_state
            print(f"  CHAIN round {round_idx} REJECTED  "
                  f"({outcome.num_ok} ok / {outcome.num_reject} reject) "
                  f"— rolling back to last finalized model", flush=True)

        # 5) Evaluate on the global test set.
        global_model.load_state_dict(global_state)
        global_model.to(device)
        eval_metrics = _evaluate(global_model, test_loader, device, model_type)
        round_wall = time.perf_counter() - round_t0

        print(
            f"  EVAL acc={eval_metrics['accuracy']:.4f}  "
            f"f1={eval_metrics['f1_macro']:.4f}  "
            f"loss={eval_metrics['eval_loss']:.4f}  "
            f"wall={round_wall:.2f}s  chain={chain_commit_total*1000:.1f}ms",
            flush=True,
        )

        # 6) Lifecycle — run inference on lifecycle subset, report+verify hits.
        lc_reported = 0
        lc_verified = 0
        if outcome.finalized:
            global_model.eval()
            with torch.no_grad():
                if model_type == "gat":
                    for batch in lifecycle_test_loader:
                        batch = batch.to(device)
                        logits, _ = global_model(batch.x, batch.edge_index, batch.batch)
                        probs = torch.softmax(logits, dim=-1)
                        preds = probs.argmax(dim=-1)
                        n_graphs = (int(batch.batch.max().item()) + 1
                                    if len(batch.batch) > 0 else 0)
                        for g in range(n_graphs):
                            pred_class = int(preds[g].item())
                            if pred_class == 0:
                                continue
                            confidence = float(probs[g, pred_class].item()) * 100.0
                            if confidence < 30.0:
                                continue
                            node_mask = batch.batch == g
                            contract_hash = hashlib.sha256(
                                batch.x[node_mask].cpu().numpy().tobytes()
                            ).hexdigest()
                            evidence_hash = (
                                agg_result.evidence_hash
                                if agg_result.evidence_hash
                                else hashlib.sha256(contract_hash.encode()).hexdigest()
                            )
                            try:
                                entry_id = lifecycle.report_vuln(
                                    contract_hash=contract_hash,
                                    vuln_class=pred_class,
                                    evidence_hash=evidence_hash,
                                    round_=round_idx,
                                    confidence=confidence,
                                )
                                lc_reported += 1
                                lifecycle.verify_vuln(entry_id, outcome.num_ok)
                                lc_verified += 1
                            except Exception:
                                pass
                else:
                    for input_ids, attention_mask, _labels in lifecycle_test_loader:
                        input_ids = input_ids.to(device)
                        attention_mask = attention_mask.to(device)
                        logits = global_model(input_ids, attention_mask)
                        probs = torch.softmax(logits, dim=-1)
                        preds = probs.argmax(dim=-1)
                        for i in range(input_ids.size(0)):
                            pred_class = int(preds[i].item())
                            if pred_class == 0:
                                continue
                            confidence = float(probs[i, pred_class].item()) * 100.0
                            if confidence < 30.0:
                                continue
                            contract_hash = hashlib.sha256(
                                input_ids[i].cpu().numpy().tobytes()
                            ).hexdigest()
                            evidence_hash = (
                                agg_result.evidence_hash
                                if agg_result.evidence_hash
                                else hashlib.sha256(contract_hash.encode()).hexdigest()
                            )
                            try:
                                entry_id = lifecycle.report_vuln(
                                    contract_hash=contract_hash,
                                    vuln_class=pred_class,
                                    evidence_hash=evidence_hash,
                                    round_=round_idx,
                                    confidence=confidence,
                                )
                                lc_reported += 1
                                lifecycle.verify_vuln(entry_id, outcome.num_ok)
                                lc_verified += 1
                            except Exception:
                                pass
            logger.info(
                "Lifecycle round %d: reported=%d  verified=%d",
                round_idx, lc_reported, lc_verified,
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
            ])

    # ---- summary + plots --------------------------------------------------
    # Save the exact global state used during training so eval scripts can
    # load it directly instead of reconstructing from client checkpoints.
    torch.save(global_state, os.path.join(artifact_dir, "global_model_final.pt"))

    final_eval = _evaluate(global_model, test_loader, device, model_type)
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
    }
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
