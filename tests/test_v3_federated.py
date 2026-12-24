"""FunctionGATv3 (GroupNorm) in the verifiable FL loop.

One real run of src.fl_loop.run on the v3 smoke config (tmp directory) is
shared by the loop tests. Two test-only overrides are applied to that run
and nothing else:
  * fl_loop._lifecycle_reportable returns True, so every hold-out prediction
    (all of which are class 0 after two bounded rounds) goes through the v3
    lifecycle report path;
  * every validator rejects round 2, so the loop must retain round 1.
Failure tests mutate copies of that run's artifacts; nothing under the
repository's data, outputs or checkpoints is written.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from src import fl_loop
from src import model_binding as mb
from src.aggregator import FedAvgAggregator
from src.client import ClientUpdate
from src.dataset_v3 import DatasetIntegrityError
from src.fgat_v3_federated import (
    ROOT,
    SourceIndex,
    V3IntegrationError,
    V3ManifestDataset,
    build_function_gat_v3,
    check_federated_state_schema,
    load_run_checkpoint_v3,
    read_manifest_v3,
)
from src.gat_model_v3 import FunctionGATv3
from src import graph_v3 as G
from src.hashing import hash_state_dict, hash_update_commitment
from src.lifecycle import (
    MalformedLifecycleRecord,
    MockLifecycleChain,
    ProvenanceRejected,
    hash_prediction_evidence,
)
from src.mock_chain import MockPureChain, RoundOutcome
from src.model import build_model_from_config
from src.model_dispatch import EVIDENCE_UNAVAILABLE_V3, GraphInterfaceError, graph_forward
from src.modes import UnsupportedModeError, validate_config
from src.provenance import CheckpointProvenanceError
from src.validator import Validator, ValidatorVerdict
from src.evidence_policy import V3_EVIDENCE_POLICY

CONFIG = ROOT / "v3_integration" / "configs" / "smoke_fgat_v3_fedavg.yaml"
SPLIT = ROOT / "data" / "splits" / "fgat_v3"


def _cfg() -> dict:
    return yaml.safe_load(CONFIG.read_text())


@pytest.fixture(scope="module")
def pool():
    return read_manifest_v3(SPLIT, "client_train")["entries"]


@pytest.fixture(scope="module")
def loop_run(tmp_path_factory):
    cfg = _cfg()
    out = tmp_path_factory.mktemp("v3loop")
    cfg["output_root"] = str(out)
    cfg["experiment_name"] = "t"
    original = Validator.verify_round

    def reject_round_2(self, round_, chain):
        v = original(self, round_, chain)
        if round_ == 2:
            return ValidatorVerdict(self.validator_id, round_, "REJECT", "test_forced_reject",
                                    v.recomputed_hash, v.reported_hash)
        return v

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fl_loop, "_lifecycle_reportable", lambda c, p: True)
        mp.setattr(Validator, "verify_round", reject_round_2)
        mp.setattr(fl_loop, "generate_plots", lambda **k: None)
        fl_loop.run(copy.deepcopy(cfg))
    run = out / "t"
    res = run / "results"
    return SimpleNamespace(
        cfg=cfg, run=run, res=res, art=res / "artifacts",
        final=json.loads((res / "final_metrics.json").read_text()),
        ledger=json.loads((res / "chain_ledger.json").read_text()),
        provenance=json.loads((run / "run_provenance.json").read_text()),
        rows=list(csv.DictReader(open(res / "round_metrics.csv"))),
        records=[json.loads(l) for l in (res / "prediction_records.jsonl").read_text().splitlines()],
        lifecycle=json.loads((res / "vuln_lifecycle.json").read_text()),
        factory=lambda: build_model_from_config(cfg),
    )


def _replay_chain(ledger, path, rounds=(1, 2), update_hash=None, evidence_hash=None,
                  finalize=True) -> MockPureChain:
    chain = MockPureChain(str(path), num_validators=4, quorum=3)
    for u in ledger["updates"]:
        if u["round"] in rounds:
            h = (update_hash or {}).get((u["round"], u["client_id"]), u["update_hash"])
            chain.submit_update(u["round"], u["client_id"], h)
    for g in ledger["globals"]:
        if g["round"] in rounds:
            chain.submit_global(round_=g["round"], global_model_hash=g["global_model_hash"],
                                aggregation_rule=g["aggregation_rule"], weights=g["weights"],
                                client_update_hashes=g["client_update_hashes"],
                                evidence_hash=(evidence_hash if evidence_hash is not None
                                               else g.get("evidence_hash", "")))
    if finalize:
        for v in ledger["verdicts"]:
            if v["round"] in rounds:
                chain.submit_verdict(round_=v["round"], validator_id=v["validator_id"],
                                     verdict=v["verdict"], recomputed_hash=v["recomputed_hash"],
                                     reported_hash=v["reported_hash"])
        for r in rounds:
            chain.finalize_round(r)
    return chain


def _fedavg(art: Path, ledger: dict, r: int) -> dict:
    metas = {u["client_id"]: json.loads((art / f"round{r:03d}_{u['client_id']}_meta.json").read_text())
             for u in ledger["updates"] if u["round"] == r}
    total = sum(m["num_samples"] for m in metas.values())
    acc = None
    for cid, m in metas.items():
        st = torch.load(art / f"round{r:03d}_{cid}.pt", weights_only=True)
        if acc is None:
            acc = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in st.items()}
        for k in acc:
            acc[k] = acc[k] + st[k].to(torch.float32) * (m["num_samples"] / total)
    return acc


# ------------------------------------------------------------ config -------

def test_smoke_config_is_supported_and_builds_v3():
    cfg = _cfg()
    caveats = validate_config(cfg)
    assert any("FunctionGATv3 produces no node-attribution" in c for c in caveats)
    model = build_model_from_config(cfg)
    assert isinstance(model, FunctionGATv3)
    ident = model.identity()
    assert (ident["norm"], ident["representation"], ident["node_feature_dim"],
            ident["num_relations"]) == ("groupnorm", "fgat-v3.0", 281, 16)
    schema = check_federated_state_schema(model)
    assert schema["buffers"] == [] and set(schema["dtypes"]) == {"torch.float32"}


def test_historical_function_gat_config_is_not_redirected():
    cfg = yaml.safe_load((ROOT / "phase2a/configs/smoke_fgat_fedavg.yaml").read_text())
    from src.gat_model import FunctionGAT
    model = build_model_from_config(cfg)
    assert isinstance(model, FunctionGAT) and not isinstance(model, FunctionGATv3)


@pytest.mark.parametrize("path,value", [
    (("model", "architecture"), "function_gat"),
    (("dataset", "loader"), "function_graph_manifest"),
    (("model", "norm"), "batchnorm"),
    (("model", "norm"), "layernorm"),
    (("aggregation", "rule"), "krum"),
    (("aggregation", "rule"), "fltrust"),
    (("privacy", "secagg_enabled"), True),
    (("privacy", "dp_enabled"), True),
    (("attack", "client_attack_enabled"), True),
    (("attack", "aggregator_dishonest"), True),
    (("attack", "dishonest_evidence"), True),
    (("blockchain", "backend"), "purechain"),
    (("federated", "init_checkpoint"), "outputs/paper1/best_function_function_gat.pt"),
    (("federated", "max_steps_per_round"), 0),
    (("federated", "max_steps_per_round"), True),
    (("federated", "fedprox_mu"), 0.01),
])
def test_unintegrated_modes_are_refused(path, value):
    cfg = _cfg()
    cfg[path[0]][path[1]] = value
    with pytest.raises(UnsupportedModeError):
        validate_config(cfg)


def test_batchnorm_v3_is_rejected_regression():
    cfg = _cfg()
    cfg["model"]["norm"] = "batchnorm"
    with pytest.raises(V3IntegrationError):
        build_function_gat_v3(cfg)
    bn = FunctionGATv3(G.FEATURE_DIM, G.NUM_RELATIONS, norm="batchnorm")
    with pytest.raises(V3IntegrationError):
        check_federated_state_schema(bn)
    # What FedAvg would return for it: every tensor float32. Installation
    # must fail (num_batches_tracked is int64 in the model), not cast.
    fedavg_like = {k: v.to(torch.float32) for k, v in bn.state_dict().items()}
    current = mb.initial_identity(mb.snapshot_state(bn.state_dict()))
    outcome = RoundOutcome(1, True, hash_state_dict(fedavg_like), 4, 0, 0.0)
    res = mb.install_candidate(
        lambda: FunctionGATv3(G.FEATURE_DIM, G.NUM_RELATIONS, norm="batchnorm"),
        fedavg_like, outcome, current, 1)
    assert res.status == mb.FAILED and res.identity == current


# --------------------------------------------------------------- data ------

def test_loader_keeps_identity_and_relations_through_batching(pool):
    from src.graph_data import make_graph_loader
    entries = pool[:20]
    ds = V3ManifestDataset(entries)
    seen = []
    for batch in make_graph_loader(ds, batch_size=8, shuffle=False):
        assert batch.edge_type.shape == (batch.edge_index.size(1),)
        assert batch.edge_type.dtype == torch.int64
        for data in batch.to_data_list():
            seen.append((data.function_id, G.model_input_hash(data)))
    assert seen == [(e["function_id"], e["model_input_sha256"]) for e in entries]


@pytest.mark.parametrize("mutate", [
    lambda d: d.x.__setitem__((0, 0), d.x[0, 0] + 1),
    lambda d: d.edge_type.__setitem__(0, (int(d.edge_type[0]) + 1) % G.NUM_RELATIONS),
    lambda d: d.edge_index.__setitem__((1, 0), (int(d.edge_index[1, 0]) + 1) % d.num_nodes),
    lambda d: setattr(d, "function_id", "other#fn0"),
    lambda d: setattr(d, "y", torch.tensor([3 - int(d.y)])),
], ids=["x", "edge_type", "edge_index", "function_id", "label"])
def test_post_load_mutation_is_refused(pool, mutate):
    entry = next(e for e in pool if e["label"] == 0)
    ds = V3ManifestDataset([entry])
    ds[0]
    mutate(ds._cache[0])
    with pytest.raises(DatasetIntegrityError, match="changed after loading"):
        ds[0]


def test_tampered_graph_file_copy_is_refused(pool, tmp_path):
    a, b = pool[0], pool[1]
    for e in (a, b):
        (tmp_path / e["graph_path"]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / e["graph_path"], tmp_path / e["graph_path"])
    V3ManifestDataset([a], root=tmp_path)            # the copy itself is accepted
    shutil.copyfile(ROOT / b["graph_path"], tmp_path / a["graph_path"])
    with pytest.raises(DatasetIntegrityError, match="file sha256"):
        V3ManifestDataset([a], root=tmp_path)


def test_tampered_manifest_copy_is_refused(tmp_path):
    for name in ("SHA256SUMS", "client_train.json", "train.json", "split_report.json"):
        shutil.copyfile(SPLIT / name, tmp_path / name)
    read_manifest_v3(tmp_path, "client_train")
    doc = json.loads((tmp_path / "client_train.json").read_text())
    doc["entries"][0]["label"] = 3 - doc["entries"][0]["label"]
    raw = json.dumps(doc).encode()
    (tmp_path / "client_train.json").write_bytes(raw)
    with pytest.raises(DatasetIntegrityError, match="SHA256SUMS"):
        read_manifest_v3(tmp_path, "client_train")
    # Re-sealing SHA256SUMS does not help: manifest_sha256 still differs.
    sums = (tmp_path / "SHA256SUMS").read_text().splitlines()
    sums = [f"{hashlib.sha256(raw).hexdigest()}  client_train.json" if l.endswith("client_train.json")
            else l for l in sums]
    (tmp_path / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    with pytest.raises(DatasetIntegrityError, match="manifest_sha256"):
        read_manifest_v3(tmp_path, "client_train")


def test_legacy_split_record_refuses_v3_split():
    from src.graph_data import split_record
    with pytest.raises(ValueError, match="fgat-v3.0"):
        split_record(str(SPLIT))


# ----------------------------------------------------------- dispatch ------

def test_forward_dispatch_and_invalid_edge_types(pool):
    from torch_geometric.data import Batch, Data
    data = V3ManifestDataset([pool[0]])[0]
    model = build_model_from_config(_cfg()).eval()
    batch = Batch.from_data_list([data])
    logits, ev = graph_forward(model, batch)
    assert logits.shape == (1, 4) and ev is None
    with torch.no_grad():
        direct, extra = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
    assert torch.equal(direct, graph_forward(model, batch)[0]) and extra == {}
    untyped = Batch.from_data_list([Data(x=data.x, edge_index=data.edge_index, y=data.y)])
    with pytest.raises(GraphInterfaceError, match="edge_type"):
        graph_forward(model, untyped)
    for bad in (torch.full_like(batch.edge_type, G.NUM_RELATIONS),
                torch.full_like(batch.edge_type, -1), batch.edge_type[:-1]):
        b = batch.clone()
        b.edge_type = bad
        with pytest.raises(ValueError, match="edge_type"):
            graph_forward(model, b)
    legacy = build_model_from_config(
        yaml.safe_load((ROOT / "phase2a/configs/smoke_fgat_fedavg.yaml").read_text()))
    typed = Batch.from_data_list([Data(x=torch.zeros(3, 41), edge_index=torch.tensor([[0, 1], [1, 2]]),
                                       edge_type=torch.tensor([0, 1]), y=torch.tensor([0]))])
    with pytest.raises(GraphInterfaceError, match="untyped"):
        graph_forward(legacy, typed)


def test_dispatch_has_no_signature_fallback():
    import inspect
    from src import model_dispatch
    assert "except TypeError" not in inspect.getsource(model_dispatch)


# ----------------------------------------------------------- evidence ------

def _upd(cid, status, summary=None):
    return ClientUpdate(client_id=cid, round=1, state_dict={"w": torch.ones(2)}, update_hash="0" * 64,
                        num_samples=1, evidence_summary=summary, evidence_status=status)


def test_aggregator_evidence_status_consistency():
    agg = FedAvgAggregator(evidence_policy=V3_EVIDENCE_POLICY)
    res = agg.aggregate([_upd("a", EVIDENCE_UNAVAILABLE_V3), _upd("b", EVIDENCE_UNAVAILABLE_V3)], 1)
    assert res.evidence_hash == "" and res.global_evidence is None
    assert res.evidence_status == EVIDENCE_UNAVAILABLE_V3
    with pytest.raises(ValueError, match="evidence_status_missing:b"):
        agg.aggregate([_upd("a", EVIDENCE_UNAVAILABLE_V3), _upd("b", None)], 1)
    with pytest.raises(ValueError, match="evidence_present_but_declared_unavailable:a"):
        agg.aggregate([_upd("a", EVIDENCE_UNAVAILABLE_V3,
                            {"top_node_ids": [0], "scores": [0.0]})], 1)


def _artifact_copy(loop_run, tmp_path) -> Path:
    d = tmp_path / "artifacts"
    d.mkdir()
    for f in loop_run.art.glob("round001_*"):
        shutil.copyfile(f, d / f.name)
    return d


def _verify(art, chain) -> ValidatorVerdict:
    return Validator("v", artifact_dir=str(art), require_metadata=True, evidence_policy=V3_EVIDENCE_POLICY).verify_round(1, chain)


def test_validator_accepts_untampered_copy(loop_run, tmp_path):
    art = _artifact_copy(loop_run, tmp_path)
    v = _verify(art, _replay_chain(loop_run.ledger, tmp_path / "l.json", rounds=(1,), finalize=False))
    assert (v.verdict, v.reason, v.weights_source) == ("OK", "hash_match", "derived")


def test_validator_rejects_evidence_file_declared_absent(loop_run, tmp_path):
    art = _artifact_copy(loop_run, tmp_path)
    (art / "round001_client_00_evidence.json").write_text(
        json.dumps({"top_node_ids": [0], "scores": [0.0]}))
    v = _verify(art, _replay_chain(loop_run.ledger, tmp_path / "l.json", rounds=(1,), finalize=False))
    assert v.verdict == "REJECT" and v.reason == "evidence_present_but_declared_unavailable:client_00"


@pytest.mark.parametrize("new_status,reason", [
    (None, "evidence_status_missing:client_01"),
    ("unavailable:other", "evidence_status_wrong:client_01")])
def test_validator_rejects_inconsistent_status_even_if_recommitted(loop_run, tmp_path, new_status,
                                                                    reason):
    art = _artifact_copy(loop_run, tmp_path)
    meta_path = art / "round001_client_01_meta.json"
    meta = json.loads(meta_path.read_text())
    meta.pop("evidence_status")
    if new_status:
        meta["evidence_status"] = new_status
    meta_path.write_text(json.dumps(meta))
    state = torch.load(art / "round001_client_01.pt", weights_only=True)
    recommitted = hash_update_commitment(state, None, meta)
    chain = _replay_chain(loop_run.ledger, tmp_path / "l.json", rounds=(1,), finalize=False,
                          update_hash={(1, "client_01"): recommitted})
    v = _verify(art, chain)
    assert v.verdict == "REJECT" and v.reason == reason


def test_validator_rejects_posted_evidence_hash_without_evidence(loop_run, tmp_path):
    art = _artifact_copy(loop_run, tmp_path)
    chain = _replay_chain(loop_run.ledger, tmp_path / "l.json", rounds=(1,), finalize=False,
                          evidence_hash="ab" * 32)
    v = _verify(art, chain)
    assert v.verdict == "REJECT" and v.reason == "evidence_hash_without_evidence"


# ------------------------------------------------------------- loop --------

def test_loop_reads_only_train_manifests(loop_run):
    split = loop_run.provenance["split"]
    assert split["manifests_opened"] == ["train", "client_train"]
    assert set(split["manifests_not_opened"]) == {"val", "test", "fltrust_root"}
    assert split["test_loaded"] is False and loop_run.final["final_metrics"] == {}
    pm = split["partition_meta"]
    assert pm["family_overlap_between_clients"] == 0 and pm["unit_overlap_between_clients"] == 0
    assert split["subset_meta"]["family_overlap_train_holdout"] == 0
    assert loop_run.provenance["confirmatory"] is False


def test_loop_bounded_steps_and_state_changes(loop_run):
    logs = loop_run.final["client_round_logs"]
    sizes = loop_run.provenance["split"]["partition_meta"]["sizes"]
    assert len(set(sizes)) == 3
    for (cid, rounds), n in zip(sorted(logs.items()), sizes):
        assert [r["round"] for r in rounds] == [1, 2]
        for r in rounds:
            assert r["optimizer_steps"] == min(4, -(-n // 16))
            assert r["num_samples_committed"] == n
            assert r["tensors_changed"] > 0 and r["delta_l2"] > 0


def test_loop_identity_agreement_and_aggregation_replay(loop_run):
    inst = loop_run.final["model_installation_log"]
    out = {o["round"]: o for o in loop_run.ledger["outcomes"]}
    glob = {g["round"]: g for g in loop_run.ledger["globals"]}
    cand1 = _fedavg(loop_run.art, loop_run.ledger, 1)
    d1 = hash_state_dict(cand1)
    _, loaded = mb.load_exact(loop_run.factory, cand1)
    assert not mb.compare_states_exact(cand1, loaded)
    assert d1 == glob[1]["global_model_hash"] == out[1]["accepted_global_hash"] \
        == inst[0]["active_model"]["state_digest"] == loop_run.rows[0]["active_model_digest"]
    assert inst[0]["active_model"]["raw_state_sha256"] == mb.raw_state_digest(cand1)
    assert inst[0]["active_model"]["accepted_round"] == 1
    assert glob[1]["evidence_hash"] == "" and inst[0]["evidence_status"] == EVIDENCE_UNAVAILABLE_V3


def test_loop_retains_model_when_candidate_rejected(loop_run):
    inst = loop_run.final["model_installation_log"]
    assert [r["installation_status"] for r in inst] == [mb.INSTALLED, mb.NOT_FINALIZED]
    cand2 = _fedavg(loop_run.art, loop_run.ledger, 2)
    assert inst[1]["candidate_digest"] == hash_state_dict(cand2)
    assert inst[1]["candidate_digest"] != inst[1]["active_model"]["state_digest"]
    assert inst[1]["active_model"] == inst[0]["active_model"] == loop_run.final["active_model_final"]
    assert loop_run.rows[1]["active_model_digest"] == inst[0]["active_model"]["state_digest"]
    assert loop_run.rows[1]["active_model_accepted_round"] == "1"
    assert all(r["attempted_round"] == 1 for r in loop_run.records)
    side = json.loads((loop_run.art / "global_model_final.pt.provenance.json").read_text())
    assert side["model_state_sha256"] == inst[0]["active_model"]["state_digest"]
    assert side["model_accepted_round"] == 1


def test_loop_lifecycle_records_are_bound(loop_run):
    sel = {e["function_id"]: e for e in
           read_manifest_v3(SPLIT, "client_train")["entries"]}
    assert loop_run.final["lifecycle_failures"] == 0
    assert len(loop_run.records) == loop_run.final["lifecycle_total_entries"] \
        == loop_run.provenance["split"]["selection_num_graphs"] > 0
    entries = loop_run.lifecycle["entries"] if "entries" in loop_run.lifecycle else loop_run.lifecycle
    entries = {e["entry_id"]: e for e in (entries.values() if isinstance(entries, dict) else entries)}
    active = loop_run.final["model_installation_log"][0]["active_model"]
    idx = SourceIndex()
    for item in loop_run.records:
        rec = item["record"]
        assert hash_prediction_evidence(rec) == item["prediction_evidence_hash"] \
            == entries[item["entry_id"]]["prediction_evidence_hash"]
        m = sel[rec["function_id"]]
        assert rec["model_input_sha256"] == m["model_input_sha256"]
        assert rec["graph_file_sha256"] == m["graph_file_sha256"]
        assert rec["contract_source_sha256"] == idx.resolve(rec["function_id"], m["source_sha256"])[0]
        assert rec["evidence"] is None and rec["evidence_status"] == EVIDENCE_UNAVAILABLE_V3
        assert rec["model_identity"] == active and rec["round"] == 1
        assert rec["model_hash"] == active["state_digest"]
        assert len(rec["probs"]) == 4 and rec["pred_class"] == max(range(4), key=rec["probs"].__getitem__)
        assert entries[item["entry_id"]]["evidence_hash"] == ""
        assert entries[item["entry_id"]]["state"].upper().endswith("VERIFIED")


def _report_kwargs(rec: dict) -> dict:
    return dict(contract_hash=rec["contract_source_sha256"], vuln_class=rec["pred_class"],
                evidence_hash="", round_=rec["round"], confidence=50.0,
                function_id=rec["function_id"], model_hash=rec["model_hash"],
                contract_version_hash=rec["contract_source_sha256"],
                prediction_evidence_hash=hash_prediction_evidence(rec), prediction_record=rec)


def test_lifecycle_refuses_wrong_references_and_inconsistent_evidence(loop_run, tmp_path):
    chain = _replay_chain(loop_run.ledger, tmp_path / "l.json")
    lc = MockLifecycleChain(str(tmp_path / "lc.json"), finalization_source=chain)
    base = loop_run.records[0]["record"]
    rejected_digest = loop_run.final["model_installation_log"][1]["candidate_digest"]

    ok = lc.report_vuln(**_report_kwargs(base))
    lc.verify_vuln(ok)

    def variant(**changes):
        rec = copy.deepcopy(base)
        rec["function_id"] = base["function_id"] + "_variant" + str(len(changes))
        for k, v in changes.items():
            if k == "identity":
                rec["model_identity"].update(v)
            else:
                rec[k] = v
        return rec

    # Rejected candidate's digest under round 1: well formed, not provable.
    r = variant(model_hash=rejected_digest, identity={"state_digest": rejected_digest})
    with pytest.raises(ProvenanceRejected, match="accepted digest"):
        lc.verify_vuln(lc.report_vuln(**_report_kwargs(r)))
    # Accepted model claimed for round 2, which was not finalized.
    r = variant(round=2, identity={"accepted_round": 2})
    r["function_id"] += "_r2"
    with pytest.raises(ProvenanceRejected, match="not finalized"):
        lc.verify_vuln(lc.report_vuln(**_report_kwargs(r)))
    # Record and identity disagree on the accepted round.
    with pytest.raises(MalformedLifecycleRecord, match="accepted_round"):
        lc.report_vuln(**_report_kwargs(variant(identity={"accepted_round": 2})))
    # Sentinel node evidence on a model that declares none.
    with pytest.raises(MalformedLifecycleRecord, match="declares evidence unavailable"):
        lc.report_vuln(**_report_kwargs(variant(evidence={"top_node_ids": [0], "scores": [0.0]})))
    # Evidence hash on the entry although the record declares none.
    kw = _report_kwargs(variant(function_id=base["function_id"] + "_eh"))
    kw["evidence_hash"] = "ab" * 32
    with pytest.raises(MalformedLifecycleRecord, match="evidence_hash is set"):
        lc.report_vuln(**kw)
    # Record changed after its digest was taken.
    kw = _report_kwargs(variant(function_id=base["function_id"] + "_tp"))
    kw["prediction_record"] = dict(kw["prediction_record"], probs=[0.25] * 4)
    with pytest.raises(MalformedLifecycleRecord, match="not the hash"):
        lc.report_vuln(**kw)


# -------------------------------------------------------- checkpoints ------

def _copy_ckpt(loop_run, tmp_path, name="final") -> Path:
    src = loop_run.art / f"global_model_{name}.pt"
    dst = tmp_path / src.name
    shutil.copyfile(src, dst)
    shutil.copyfile(src.parent / (src.name + ".provenance.json"), tmp_path / (src.name + ".provenance.json"))
    return dst


def test_run_checkpoints_reload_exactly(loop_run):
    for name in ("final", "selected"):
        model, side = load_run_checkpoint_v3(loop_run.art / f"global_model_{name}.pt", loop_run.factory)
        assert hash_state_dict(model.state_dict()) == side["model_state_sha256"]
    assert loop_run.final["checkpoint_reload_checks"]["selected"]["equals_recorded_selection_f1"]
    assert loop_run.final["checkpoint_reload_checks"]["final"]["equals_last_round_selection_metrics"]


def test_historical_checkpoint_copy_is_refused(loop_run, tmp_path):
    hist = ROOT / "outputs" / "paper1" / "best_function_function_gat.pt"
    if not hist.is_file():
        pytest.skip("historical checkpoint not present")
    dst = tmp_path / hist.name
    shutil.copyfile(hist, dst)
    with pytest.raises(CheckpointProvenanceError, match="no provenance sidecar"):
        load_run_checkpoint_v3(dst, loop_run.factory)


def test_checkpoint_with_other_architecture_identity_is_refused(loop_run, tmp_path):
    dst = _copy_ckpt(loop_run, tmp_path)
    cfg = copy.deepcopy(loop_run.cfg)
    cfg["model"]["hidden_dim"] = 64
    with pytest.raises(CheckpointProvenanceError, match="architecture identity"):
        load_run_checkpoint_v3(dst, lambda: build_model_from_config(cfg))
    side_p = Path(str(dst) + ".provenance.json")
    side = json.loads(side_p.read_text())
    side["model_architecture_identity"]["identity_sha256"] = "0" * 64
    side_p.write_text(json.dumps(side))
    with pytest.raises(CheckpointProvenanceError, match="architecture identity"):
        load_run_checkpoint_v3(dst, loop_run.factory)


def test_checkpoint_with_altered_state_is_refused(loop_run, tmp_path):
    dst = _copy_ckpt(loop_run, tmp_path)
    state = torch.load(dst, weights_only=True)
    k = next(iter(state))
    state[k] = state[k].clone()
    state[k].view(-1)[0] += 1.0
    torch.save(state, dst)
    with pytest.raises(CheckpointProvenanceError, match="file sha256"):
        load_run_checkpoint_v3(dst, loop_run.factory)
    from src.provenance import sha256_file
    side_p = Path(str(dst) + ".provenance.json")
    side = json.loads(side_p.read_text())
    side["checkpoint_sha256"] = sha256_file(dst)       # re-sealed file hash only
    side_p.write_text(json.dumps(side))
    with pytest.raises(mb.ModelBindingError, match="differs from the sidecar"):
        load_run_checkpoint_v3(dst, loop_run.factory)
