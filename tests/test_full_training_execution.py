"""exploratory_protocol_v1: execution path of fl_loop.run in full-training mode.

Control-flow tests only. Every run goes through the real fl_loop.run with the
five frozen configurations, the real full-training data builder (graphs
loaded and hash-verified), the real FederatedClient.train_one_round wrapper
(state load, fresh optimizer, weighted loss, loader, commitment, artifacts),
the real FedAvg aggregator, validators, mock chain, installation and
checkpoint code. Only the inner epoch is replaced by an explicitly SYNTHETIC
fixture: it walks the real shuffled loader, records each batch through the
client's own exposure accounting and then shifts the parameters by a
deterministic stage- and client-specific constant. No forward pass, backward
pass, gradient clipping or optimizer step happens (each raises if called),
and nothing is evaluated or scored. Fixture outputs demonstrate control flow;
they are not training results and not empirical exposure.

val / test / fltrust_root are never opened (the open() guard raises).
"""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path

import pytest
import torch
import yaml

from src import client as client_mod
from src import fgat_v3_federated as F
from src import fl_loop
from src import graph_data
from src import model_binding as mb
from src import provenance as prov
from src.aggregator import FedAvgAggregator
from src.client import FederatedClient
from src.hashing import hash_state_dict
from src.modes import UnsupportedModeError, refuse_unimplemented_full_training, validate_config

ROOT = Path(__file__).resolve().parent.parent
PROTO = ROOT / "exploratory_protocol_v1"
FROZEN_ASSIGNMENT = "df2c952b22692cf0bc02c51fdc3afa79d772b2a5e5c556392106723cabaf1718"
FROZEN_INIT = "61b58318ce73f28fa806f2608a8fece318b54cd0b2fb7a3b90130675d2aeb4dd"
GLOBAL_WEIGHTS = [7376 / (4 * n) for n in (6243, 588, 208, 337)]
STAGES = 5
# view -> (rows, batches per epoch, last batch) per training client
BUDGETS = {
    "centralized": [(7376, 461, 16)],
    "local_client_00": [(2469, 155, 5)],
    "local_client_01": [(2454, 154, 6)],
    "local_client_02": [(2453, 154, 5)],
    "fedavg": [(2469, 155, 5), (2454, 154, 6), (2453, 154, 5)],
}
CONDS = list(BUDGETS)
FORBIDDEN_FILES = {"val.json", "test.json", "fltrust_root.json"}

# One build per view for the whole module (the real builder, memoised; each
# build reads and hash-checks every graph of the view).
_BUILT: dict = {}
_REAL_BUILD = F.build_v3_full_training_datasets


def cfg(name: str) -> dict:
    return yaml.safe_load((PROTO / f"configs/{name}.yaml").read_text())


def frozen_rows(name: str) -> list[list[str]]:
    parts = [[e["function_id"] for e in json.loads(
        (PROTO / f"assignment/client_{k:02d}.json").read_text())["entries"]] for k in range(3)]
    if name == "centralized":
        return [[f for p in parts for f in p]]
    if name == "fedavg":
        return parts
    return [parts[int(name[-2:])]]


class RecordingAdam(torch.optim.Adam):
    """Real Adam construction (records it); step() is forbidden."""
    made: list = []

    def __init__(self, params, lr=1e-3, **kw):
        params = list(params)
        super().__init__(params, lr=lr, **kw)
        RecordingAdam.made.append({"obj": self, "lr": lr, "kw": dict(kw),
                                   "param_ids": [id(p) for p in params]})

    def step(self, closure=None):  # pragma: no cover - must never run
        raise AssertionError("optimizer step attempted in a control-flow test")


def _forbid(name):
    def _f(*a, **k):
        raise AssertionError(f"{name} called in full-training mode")
    return _f


class Harness:
    def __init__(self, monkeypatch, tmp_path, name, *, reject_at=None, uninstallable_at=None,
                 truncate_at=None):
        self.name, self.tmp = name, tmp_path
        self.epochs: list[dict] = []
        self.builder_calls: list[dict] = []
        self.manifests_read: list[str] = []
        self.loader_calls: list[dict] = []
        self.checkpoint_saves: list[dict] = []
        self.installs: list[int] = []
        RecordingAdam.made = []
        mp = monkeypatch
        mp.delenv("PURECHAIN_PRIVATE_KEY", raising=False)

        # -- data: real builder (memoised), spied --
        def build(*a, **k):
            self.builder_calls.append(dict(k))
            key = (k["training_view"], k["view_client"])
            if key not in _BUILT:
                _BUILT[key] = _REAL_BUILD(*a, **k)
            return _BUILT[key]
        mp.setattr(F, "build_v3_full_training_datasets", build)
        real_read = F.read_manifest_v3

        def read(d, n):
            self.manifests_read.append(n)
            if n not in ("train", "client_train"):
                raise AssertionError(f"manifest {n} read")
            return real_read(d, n)
        mp.setattr(F, "read_manifest_v3", read)
        for mod, attr in ((builtins, "open"), (io, "open")):
            real_open = getattr(mod, attr)

            def guarded(file, *a, _real=real_open, **k):
                if isinstance(file, (str, os.PathLike)) and \
                        os.path.basename(os.fspath(file)) in FORBIDDEN_FILES:
                    raise AssertionError(f"forbidden file opened: {file}")
                return _real(file, *a, **k)
            mp.setattr(mod, attr, guarded)
        real_loader = graph_data.make_graph_loader

        def loader(ds, batch_size, shuffle):
            self.loader_calls.append({"ds": ds, "batch_size": batch_size, "shuffle": shuffle})
            return real_loader(ds, batch_size=batch_size, shuffle=shuffle)
        mp.setattr(graph_data, "make_graph_loader", loader)

        # -- nothing may evaluate, score, select or run lifecycle --
        mp.setattr(F, "build_v3_federated_datasets", _forbid("build_v3_federated_datasets"))
        mp.setattr(F, "SourceIndex", _forbid("SourceIndex"))
        mp.setattr(fl_loop, "_evaluate", _forbid("_evaluate"))
        mp.setattr(fl_loop, "MockLifecycleChain", _forbid("MockLifecycleChain"))
        mp.setattr(fl_loop, "generate_plots", _forbid("generate_plots"))
        mp.setattr(fl_loop, "graph_forward", _forbid("graph_forward (loop)"))
        mp.setattr(client_mod, "graph_forward", _forbid("graph_forward (client)"))
        mp.setattr(mb, "bound_inference", _forbid("bound_inference"))
        mp.setattr(torch.nn.utils, "clip_grad_norm_", _forbid("clip_grad_norm_"))
        mp.setattr(torch.optim, "Adam", RecordingAdam)

        # -- synthetic epoch (replaces only FederatedClient._train_one_epoch) --
        harness = self

        def synthetic_epoch(self_c, model, loader_, optimizer, criterion, global_params=None):
            stage = self_c._exposure_round
            k = self_c._client_idx
            rec = {"client_id": self_c.client_id, "stage": stage,
                   "incoming_digest": hash_state_dict(
                       {n: t.detach().cpu() for n, t in model.state_dict().items()}),
                   "optimizer": optimizer, "optimizer_state_empty": len(optimizer.state) == 0,
                   "optimizer_param_ids": [id(p) for p in model.parameters()],
                   "criterion_weight": criterion.weight.detach().cpu().tolist(),
                   "client_class_weights": self_c.class_weights.tolist(),
                   "dataset_ids": [e["function_id"] for e in self_c.dataset.entries],
                   "loader_dataset_is_client": loader_.dataset is self_c.dataset,
                   "loader_shuffles": isinstance(loader_.sampler, torch.utils.data.RandomSampler),
                   "global_params": global_params}
            harness.epochs.append(rec)
            n_batches = 0
            for batch in loader_:
                if truncate_at == stage and n_batches == 3:
                    break
                fids = batch.function_id
                fids = list(fids) if isinstance(fids, (list, tuple)) else [fids]
                self_c._count_step(batch.num_graphs)
                self_c._expose("completed", batch.y, fids, batch_size=batch.num_graphs)
                self_c._record_loss(-1.0, batch.num_graphs)  # SYNTHETIC placeholder
                n_batches += 1
            # Deterministic, stage- and client-specific parameter shift.
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(1e-3 * stage + 1e-4 * (k + 1))
        mp.setattr(FederatedClient, "_train_one_epoch", synthetic_epoch)

        # -- failure injection through the real components --
        real_agg = FedAvgAggregator.aggregate

        def aggregate(self_a, updates, round_, global_state=None):
            res = real_agg(self_a, updates, round_, global_state=global_state)
            if reject_at == round_:
                # The posted hash names another state: the validators'
                # recomputation disagrees and the round is not finalized.
                res.posted_hash = hashlib.sha256(b"synthetic-other-state").hexdigest()
            return res
        mp.setattr(FedAvgAggregator, "aggregate", aggregate)
        real_install = mb.install_candidate

        def install(factory, cand, outcome, current, round_):
            self.installs.append(round_)
            if uninstallable_at == round_:
                # The finalized digest stands; the state handed to
                # installation is not that state, so it must be refused.
                cand = {n: t.clone() for n, t in cand.items()}
                first = next(iter(cand))
                cand[first] = cand[first] + 1.0
            return real_install(factory, cand, outcome, current, round_)
        mp.setattr(mb, "install_candidate", install)
        real_save = prov.save_checkpoint

        def save(state, path, *a, **k):
            self.checkpoint_saves.append({"path": str(path), "after_installs": list(self.installs),
                                          "selected_on": k.get("selected_on")})
            return real_save(state, path, *a, **k)
        mp.setattr(prov, "save_checkpoint", save)

        self.cfg = cfg(name)
        self.cfg["output_root"] = str(tmp_path / "runs")
        self.out = tmp_path / "runs" / self.cfg["experiment_name"]
        self.res = self.out / "results"

    def run(self):
        fl_loop.run(self.cfg)

    def json(self, rel):
        return json.loads((self.out / rel).read_text())

    def jsonl(self, rel):
        return [json.loads(x) for x in (self.out / rel).read_text().splitlines()]


def _common_no_eval_checks(h: Harness):
    assert set(h.manifests_read) <= {"train", "client_train"}
    for name in ("round_metrics.csv", "vuln_lifecycle.json", "final_metrics.json",
                 "prediction_records.jsonl"):
        assert not (h.res / name).exists(), name
    assert not (h.res / "artifacts/global_model_selected.pt").exists()
    assert not (h.res / "artifacts/global_model_final.pt").exists()
    # every loader built in the run is a shuffled training loader of a client
    client_ds = {id(e["ds"]) for e in h.loader_calls}
    assert all(c["shuffle"] is True and c["batch_size"] == 16 for c in h.loader_calls)
    assert client_ds <= {id(d) for d in _BUILT[next(iter(
        (c["training_view"], c["view_client"]) for c in h.builder_calls))]["clients"]}
    rp = h.json("run_provenance.json")
    assert rp["split"]["selection_split"] is None and rp["split"]["test_loaded"] is False
    assert rp["split"]["subset"] is None and rp["per_round_eval_split"] is None
    assert rp["split"]["step_cap"]["binding"] is False
    assert not any("integration smoke" in r for r in rp["non_confirmatory_reasons"])
    assert rp["confirmatory"] is False


# ---------------------------------------------------------------- success ---

@pytest.mark.parametrize("name", CONDS)
def test_successful_run_five_stages(name, monkeypatch, tmp_path):
    h = Harness(monkeypatch, tmp_path, name)
    h.run()
    budgets = BUDGETS[name]
    n_cl = len(budgets)

    # (a) data routing: the builder got this config's view and the full frozen
    # assignment digest; each client trains exactly its frozen rows.
    c = h.cfg["dataset"]
    view = c["training_view"]
    want_view = ("pooled", None) if view == "pooled" else ("all_clients", None) \
        if view == "all_clients" else ("client", int(view[-2:]))
    assert [(b["training_view"], b["view_client"]) for b in h.builder_calls] == [want_view]
    assert h.builder_calls[0]["expected_assignment_sha256"] == FROZEN_ASSIGNMENT
    assert h.builder_calls[0]["max_steps_per_round"] == 461
    rows = frozen_rows(name)
    for e in h.epochs:
        assert e["dataset_ids"] == rows[int(e["client_id"][-2:])] or \
            Counter(e["dataset_ids"]) == Counter(rows[int(e["client_id"][-2:])])
        assert e["loader_dataset_is_client"] and e["loader_shuffles"]
        assert e["global_params"] is None
    rp = h.json("run_provenance.json")
    assert rp["split"]["assignment_sha256"] == FROZEN_ASSIGNMENT
    assert [x["num_graphs"] for x in rp["split"]["clients"]] == [b[0] for b in budgets]

    # (b)/(c) no selection/test data, loaders, evaluation, lifecycle
    _common_no_eval_checks(h)

    # (d) exactly five stages
    assert sorted({e["stage"] for e in h.epochs}) == [1, 2, 3, 4, 5]
    assert len(h.epochs) == STAGES * n_cl
    stage_log = h.jsonl("results/stage_log.jsonl")
    assert [r["stage"] for r in stage_log] == [1, 2, 3, 4, 5]
    assert h.installs == [1, 2, 3, 4, 5]
    ver = h.json("results/verification_log.json")
    assert [o["round"] for o in ver["outcomes"]] == [1, 2, 3, 4, 5]
    assert all(o["finalized"] for o in ver["outcomes"])

    # (e) continuity: stage 1 starts from the frozen initialisation, stage s
    # from the model installed after s-1; every installed state differs.
    installed = [r["installed_model"]["state_digest"] for r in stage_log]
    assert len(set(installed + [FROZEN_INIT])) == STAGES + 1
    for e in h.epochs:
        want = FROZEN_INIT if e["stage"] == 1 else installed[e["stage"] - 2]
        assert e["incoming_digest"] == want, (e["client_id"], e["stage"])
    assert [r["installed_model"]["accepted_round"] for r in stage_log] == [1, 2, 3, 4, 5]
    assert rp["initial_model"]["state_digest"] == FROZEN_INIT
    assert rp["initial_model"]["equals_protocol_initialisation"] is True
    audit0 = json.loads((h.res / "stage_states/stage_00_installed_state.pt.audit.json").read_text())
    assert audit0["model_state_sha256"] == FROZEN_INIT

    # (f) a fresh optimizer per client per stage, lr 1e-3, default settings,
    # over that stage's freshly loaded model; no step (step() raises).
    assert len(RecordingAdam.made) == STAGES * n_cl
    assert len({id(m["obj"]) for m in RecordingAdam.made}) == STAGES * n_cl
    assert all(m["lr"] == 0.001 and m["kw"] == {} for m in RecordingAdam.made)
    for e, m in zip(h.epochs, RecordingAdam.made):
        assert e["optimizer"] is m["obj"] and e["optimizer_state_empty"]
        assert e["optimizer_param_ids"] == m["param_ids"]

    # (g) the frozen global class weights in every client of every condition
    w32 = torch.tensor(GLOBAL_WEIGHTS, dtype=torch.float32).tolist()
    assert all(e["criterion_weight"] == w32 and e["client_class_weights"] == w32
               for e in h.epochs)
    assert rp["split"]["class_weights"] == w32
    if name.startswith("local_"):
        local = Counter(r for r in rows[0])
        labels = {x["function_id"]: x["label"] for x in F.read_manifest_v3(
            ROOT / "data/splits/fgat_v3", "train")["entries"]}
        lc = Counter(labels[f] for f in rows[0])
        local_w = torch.tensor([len(rows[0]) / (4 * lc[k]) for k in range(4)],
                               dtype=torch.float32).tolist()
        assert local_w != w32 and sum(local.values()) == len(rows[0])

    # exposure budgets through the client's own accounting (synthetic fixture)
    expo = h.jsonl("results/batch_exposure.jsonl")
    for s in range(1, STAGES + 1):
        for k, (n, nb, last) in enumerate(budgets):
            recs = [r for r in expo if r["round"] == s and r["client_id"] == f"client_{k:02d}"]
            assert len(recs) == nb and all(r["status"] == "completed" for r in recs)
            assert [r["batch_size"] for r in recs[:-1]] == [16] * (nb - 1)
            assert recs[-1]["batch_size"] == last and sum(r["batch_size"] for r in recs) == n
            assert Counter(f for r in recs for f in r["function_ids"]) == Counter(rows[k])
        ce = [x for x in stage_log[s - 1]["client_epochs"]]
        assert [(x["rows"], x["batches"], x["last_batch"]) for x in ce] == budgets
    losses = h.jsonl("results/train_losses.jsonl")
    assert len(losses) == STAGES * n_cl
    assert [x["num_steps"] for x in losses] == [b[1] for _ in range(STAGES) for b in budgets]

    # (h) the final checkpoint is written once, after stage 5 was installed,
    # and identifies the stage-5 model; file hash != state digest.
    assert [s_["after_installs"] for s_ in h.checkpoint_saves] == [[1, 2, 3, 4, 5]]
    assert h.checkpoint_saves[0]["selected_on"] == "none_fixed_final_stage"
    comp = h.json("results/run_completion.json")
    fm = comp["final_model"]
    assert comp["status"] == "completed" and comp["stages_completed"] == STAGES
    assert fm["originating_stage"] == 5 and fm["accepted_round"] == 5
    assert fm["model_state_sha256"] == installed[-1]
    ck = Path(fm["checkpoint"])
    assert ck.name == "global_model_final_stage.pt"
    assert fm["checkpoint_file_sha256"] == hashlib.sha256(ck.read_bytes()).hexdigest()
    assert fm["checkpoint_file_sha256"] != fm["model_state_sha256"]
    model, side = F.load_run_checkpoint_v3(ck, lambda: __import__(
        "src.model", fromlist=["x"]).build_model_from_config(h.cfg))
    assert side["originating_stage"] == 5 and side["model_state_sha256"] == installed[-1]
    assert hash_state_dict(model.state_dict()) == installed[-1]
    assert not (h.res / "protocol_failure.json").exists()
    assert h.json("run_provenance.json")["status"] == "completed"
    # intermediate audit states are not checkpoints (no sidecar; refused)
    for s in range(STAGES + 1):
        p = h.res / f"stage_states/stage_{s:02d}_installed_state.pt"
        assert p.exists()
        with pytest.raises(prov.CheckpointProvenanceError):
            F.load_run_checkpoint_v3(p, lambda: None)


# ---------------------------------------------------------------- failure ---

def _failure_checks(h: Harness, stage: int, kind: str):
    with pytest.raises(fl_loop.FullTrainingProtocolFailure, match=f"stage {stage}/5 {kind}"):
        h.run()
    pf = h.json("results/protocol_failure.json")
    assert pf["status"] == "protocol_failure" and pf["failure_kind"] == kind
    assert pf["attempted_stage"] == stage and pf["stages_completed"] == stage - 1
    assert pf["final_stage_result"] is None and pf["final_checkpoint"] is None
    # stopped immediately: no client trained a later stage, nothing installed later
    assert max(e["stage"] for e in h.epochs) == stage
    assert h.installs == list(range(1, stage + 1)) or kind == "stage_incomplete"
    # no final checkpoint or completion record exists
    assert h.checkpoint_saves == []
    assert not (h.res / "run_completion.json").exists()
    assert not (h.res / "artifacts/global_model_final_stage.pt").exists()
    rp = h.json("run_provenance.json")
    assert rp["status"] == "protocol_failure" and "checkpoints" not in rp
    stage_log = h.jsonl("results/stage_log.jsonl") if stage > 1 else []
    assert [r["stage"] for r in stage_log] == list(range(1, stage))
    # retained model = last installed stage (or the initialisation), with its true origin
    ret = pf["retained_model"]
    if stage == 1:
        assert ret["state_digest"] == FROZEN_INIT and ret["originating_stage"] is None
        assert ret["is_initialisation"] and ret["origin"] == "init_random"
    else:
        assert ret["state_digest"] == stage_log[-1]["installed_model"]["state_digest"]
        assert ret["originating_stage"] == stage - 1 == ret["accepted_round"]
        assert not ret["is_initialisation"]
    assert pf["retained_model_audit_state"]["stage"] == stage - 1
    assert pf["retained_model_audit_state"]["model_state_sha256"] == ret["state_digest"]
    _common_no_eval_checks(h)
    return pf


def test_rejection_stops_immediately(monkeypatch, tmp_path):
    h = Harness(monkeypatch, tmp_path, "fedavg", reject_at=3)
    pf = _failure_checks(h, 3, "rejected")
    cand = pf["candidate"]
    assert cand["attempted_stage"] == 3 and cand["finalized"] is False
    assert cand["installation_status"] == mb.NOT_FINALIZED and cand["num_ok"] == 0
    assert cand["posted_global_hash"] != cand["candidate_digest"]
    assert set(cand["client_update_hashes"]) == {"client_00", "client_01", "client_02"}


def test_installation_failure_stops_immediately(monkeypatch, tmp_path):
    h = Harness(monkeypatch, tmp_path, "local_client_01", uninstallable_at=2)
    pf = _failure_checks(h, 2, "installation_failed")
    cand = pf["candidate"]
    assert cand["finalized"] is True and cand["installation_status"] == mb.FAILED
    assert cand["accepted_global_hash"] and cand["candidate_digest"] != cand["accepted_global_hash"]
    assert "candidate digest differs from accepted digest" in pf["reasons"]


def test_failure_before_any_accepted_stage_retains_initialisation(monkeypatch, tmp_path):
    h = Harness(monkeypatch, tmp_path, "local_client_00", reject_at=1)
    pf = _failure_checks(h, 1, "rejected")
    assert pf["stage_records"] == [] and pf["initial_model"]["state_digest"] == FROZEN_INIT


def test_stage5_failure_writes_no_final_result(monkeypatch, tmp_path):
    h = Harness(monkeypatch, tmp_path, "local_client_02", uninstallable_at=5)
    pf = _failure_checks(h, 5, "installation_failed")
    assert pf["retained_model"]["originating_stage"] == 4


def test_incomplete_epoch_is_a_protocol_failure(monkeypatch, tmp_path):
    h = Harness(monkeypatch, tmp_path, "local_client_00", truncate_at=2)
    pf = _failure_checks(h, 2, "stage_incomplete")
    assert pf["candidate"] is None and h.installs == [1]
    assert "client_00 stage 2" in pf["reasons"][0]


# ------------------------------------------------------------------ guards ---

def test_other_population_or_loader_still_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("PURECHAIN_PRIVATE_KEY", raising=False)
    c = cfg("fedavg")
    c["dataset"]["population"] = "full_training_v2"
    with pytest.raises(UnsupportedModeError, match="not implemented"):
        refuse_unimplemented_full_training(c)
    c = cfg("fedavg")
    c["dataset"]["loader"] = "function_graph_manifest"
    with pytest.raises(UnsupportedModeError, match="not implemented"):
        refuse_unimplemented_full_training(c)
    c = cfg("fedavg")
    c["dataset"]["population"] = "full_training_v2"
    c["output_root"] = str(tmp_path / "runs")
    with pytest.raises(UnsupportedModeError):
        fl_loop.run(c)
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("key,value", [("rounds", 4), ("rounds", 6), ("local_epochs", 2)])
def test_stage_schedule_is_fixed(key, value):
    c = cfg("centralized")
    c["federated"][key] = value
    with pytest.raises(UnsupportedModeError, match=key):
        validate_config(c)


def test_initial_state_constant_matches_dry_run_record():
    d = json.loads((PROTO / "dry_run/results.json").read_text())
    for cond in d["conditions"].values():
        assert cond["model"]["initial_state_digest"] == \
            fl_loop.FULL_TRAINING_V1_INITIAL_STATE["state_digest"]
        assert cond["model"]["initial_raw_state_sha256"] == \
            fl_loop.FULL_TRAINING_V1_INITIAL_STATE["raw_state_sha256"]
