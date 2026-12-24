"""Post-hoc audit of a FunctionGATv3 federated smoke run (read-only on the run).

Recomputes from the saved artifacts, independently of the loop:
  * each client commitment (hash_update_commitment over state, evidence=None
    and the committed metadata) against the ledger;
  * the FedAvg candidate from the client artifacts with weights n_i / N
    derived from the committed metadata, and its digest against the posted,
    finalized and installed digests;
  * exact loading of the recomputed candidate into a fresh model from the
    run's own factory;
  * agreement among finalized, installed, evaluated (CSV) and checkpointed
    identities;
  * FedAvg float32 rounding on tensors that no client changed (reported,
    not required to be zero);
  * checkpoint reload through load_run_checkpoint_v3;
  * (v3 guard repair) the evidence policy, derived from the run's config
    (dataset.loader) and model class via policy_for_run, never from the
    client metadata: every client declaration and the posted evidence_hash
    are checked against it, and a Validator constructed with that policy
    re-verifies each round against a chain rebuilt from the ledger in a
    temporary directory (the run directory is only read).

    python -B scripts/v3_integration_replay.py <run_dir> <out.json>

<out.json> must not exist; the script refuses to overwrite.
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import model_binding as mb  # noqa: E402
from src.evidence_policy import (  # noqa: E402
    client_declaration_problem, meta_status, policy_for_run, round_evidence_hash_problem)
from src.fgat_v3_federated import load_run_checkpoint_v3  # noqa: E402
from src.hashing import hash_state_dict, hash_update_commitment  # noqa: E402
from src.mock_chain import MockPureChain  # noqa: E402
from src.model import build_model_from_config  # noqa: E402
from src.validator import Validator  # noqa: E402

V3_LOADER = "function_graph_manifest_v3"


def _rebuild_chain(ledger: dict, path: Path, round_: int) -> MockPureChain:
    """Updates and the global entry of one round, re-posted to a fresh mock ledger."""
    chain = MockPureChain(str(path), num_validators=4, quorum=3)
    for u in ledger["updates"]:
        if u["round"] == round_:
            chain.submit_update(u["round"], u["client_id"], u["update_hash"])
    for g in ledger["globals"]:
        if g["round"] == round_:
            chain.submit_global(round_=g["round"], global_model_hash=g["global_model_hash"],
                                aggregation_rule=g["aggregation_rule"], weights=g["weights"],
                                client_update_hashes=g["client_update_hashes"],
                                evidence_hash=g.get("evidence_hash", ""))
    return chain


def main(run_dir: str, out_path: str) -> None:
    run = Path(run_dir)
    res = run / "results"
    art = res / "artifacts"
    cfg = yaml.safe_load((run / "config_used.yaml").read_text())
    ledger = json.loads((res / cfg["blockchain"]["ledger_filename"]).read_text())
    final = json.loads((res / "final_metrics.json").read_text())
    rows = list(csv.DictReader(open(res / "round_metrics.csv")))
    factory = lambda: build_model_from_config(cfg)  # noqa: E731

    if Path(out_path).exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    init_model = factory()
    policy = policy_for_run(init_model, cfg["dataset"].get("loader") == V3_LOADER)
    tmp = tempfile.TemporaryDirectory(prefix="v3_replay_chain_")
    rounds = []
    for r in range(1, cfg["federated"]["rounds"] + 1):
        updates = [u for u in ledger["updates"] if u["round"] == r]
        glob = [g for g in ledger["globals"] if g["round"] == r]
        outcome = [o for o in ledger["outcomes"] if o["round"] == r]
        assert len(glob) == 1 and len(outcome) == 1, r
        glob, outcome = glob[0], outcome[0]
        states, metas, commit_ok = {}, {}, {}
        for u in updates:
            cid = u["client_id"]
            states[cid] = torch.load(art / f"round{r:03d}_{cid}.pt", weights_only=True)
            metas[cid] = json.loads((art / f"round{r:03d}_{cid}_meta.json").read_text())
            ev_file = art / f"round{r:03d}_{cid}_evidence.json"
            commit_ok[cid] = {
                "evidence_file_absent": not ev_file.exists(),
                "commitment_matches_ledger":
                    hash_update_commitment(states[cid], None, metas[cid]) == u["update_hash"],
                "evidence_status": metas[cid].get("evidence_status"),
            }
        policy_problems = [
            pr for cid in metas
            if (pr := client_declaration_problem(
                policy, cid, meta_status(metas[cid]),
                (art / f"round{r:03d}_{cid}_evidence.json").exists()))]
        rp = round_evidence_hash_problem(policy, glob.get("evidence_hash", ""))
        if rp:
            policy_problems.append(rp)
        verdict = Validator(f"replay_validator_r{r}", artifact_dir=str(art), require_metadata=True,
                            evidence_policy=policy).verify_round(
            r, _rebuild_chain(ledger, Path(tmp.name) / f"ledger_r{r}.json", r))
        total = sum(int(m["num_samples"]) for m in metas.values())
        w = {c: int(metas[c]["num_samples"]) / total for c in states}
        first = next(iter(states.values()))
        cand = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in first.items()}
        for c, st in states.items():
            for k in cand:
                cand[k] = cand[k] + st[k].to(torch.float32) * w[c]
        digest = hash_state_dict(cand)
        _, loaded = mb.load_exact(factory, cand)
        inst = final["model_installation_log"][r - 1]
        row = rows[r - 1]
        unchanged_by_all = [k for k in cand
                            if all(torch.equal(states[c][k], states[next(iter(states))][k])
                                   for c in states)]
        # A tensor no client changed is identical across the client states;
        # its FedAvg value differs from that common value only by rounding.
        rounding = [float((cand[k] - states[next(iter(states))][k]).abs().max())
                    for k in unchanged_by_all]
        rounds.append({
            "round": r,
            "clients": commit_ok,
            "evidence_policy_problems": policy_problems,
            "policy_validator_verdict": {"verdict": verdict.verdict, "reason": verdict.reason,
                                         "weights_source": verdict.weights_source,
                                         "recomputed_hash_equals_posted":
                                             verdict.recomputed_hash == glob["global_model_hash"]},
            "derived_weights": w,
            "posted_weights_equal_derived": all(abs(glob["weights"][c] - w[c]) <= 1e-12 for c in w),
            "replayed_candidate_digest": digest,
            "posted_global_hash": glob["global_model_hash"],
            "posted_evidence_hash": glob.get("evidence_hash", ""),
            "accepted_global_hash": outcome.get("accepted_global_hash"),
            "finalized": outcome["finalized"],
            "installed_digest": inst["active_model"]["state_digest"],
            "installation_status": inst["installation_status"],
            "csv_active_model_digest": row["active_model_digest"],
            "csv_active_model_accepted_round": row["active_model_accepted_round"],
            "replay_equals_posted_finalized_installed_csv": len({
                digest, glob["global_model_hash"], outcome.get("accepted_global_hash"),
                inst["active_model"]["state_digest"], row["active_model_digest"]}) == 1,
            "replayed_candidate_loads_exactly": not mb.compare_states_exact(cand, loaded),
            "replayed_raw_sha256": mb.raw_state_digest(cand),
            "installed_raw_sha256": inst["active_model"]["raw_state_sha256"],
            "tensors_identical_across_all_clients": len(unchanged_by_all),
            "fedavg_rounding_on_those_tensors": {
                "tensors_bitwise_equal_after_fedavg": sum(x == 0.0 for x in rounding),
                "max_abs_diff": max(rounding) if rounding else 0.0},
        })

    ckpts = {}
    for name in ("final", "selected"):
        path = art / f"global_model_{name}.pt"
        model, side = load_run_checkpoint_v3(path, factory)
        ckpts[name] = {"checkpoint_sha256": side["checkpoint_sha256"],
                       "model_state_sha256": side["model_state_sha256"],
                       "model_accepted_round": side["model_accepted_round"],
                       "architecture_identity_sha256":
                           side["model_architecture_identity"]["identity_sha256"],
                       "training_graph_ids_sha256": side["training_graph_ids_sha256"]}
    ckpts["final_equals_last_installed"] = \
        ckpts["final"]["model_state_sha256"] == rounds[-1]["installed_digest"]
    sel_round = final["selected_round"]
    ckpts["selected_equals_installed_at_selected_round"] = \
        ckpts["selected"]["model_state_sha256"] == rounds[sel_round - 1]["installed_digest"]

    tmp.cleanup()
    out = {"run_dir": str(run), "evidence_policy": policy.name,
           "evidence_policy_source": "policy_for_run(model from config_used.yaml, dataset.loader)",
           "architecture_identity_sha256":
           init_model.identity()["identity_sha256"], "rounds": rounds, "checkpoints": ckpts,
           "lifecycle_entries": final["lifecycle_total_entries"],
           "note": "independent recomputation from saved artifacts; not part of the loop"}
    Path(out_path).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
