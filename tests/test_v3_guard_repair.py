"""v3 guard repair: trusted evidence policy, metadata invariant, prediction
schema and batch-exposure bookkeeping.

Nothing here trains. Fixtures are byte copies (into tmp_path) of durable
artifacts of the official v3 smoke run and of the pre-repair evidence archive;
the originals are only read. Exposure bookkeeping is driven with a stub
optimizer whose step() changes no parameter, a stub forward and a list of
prebuilt batches, so no optimizer step is taken.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml
from torch_geometric.data import Batch, Data

from src import client as client_mod
from src import fl_loop
from src.aggregator import FedAvgAggregator
from src.client import EXPOSURE_SCHEMA, ClientUpdate, FederatedClient
from src.evidence_policy import (
    HISTORICAL_EVIDENCE_POLICY,
    V3_EVIDENCE_POLICY,
    EvidencePolicy,
    EvidencePolicyError,
    policy_for_run,
)
from src.hashing import hash_evidence, hash_metadata, hash_state_dict, hash_update_commitment
from src.lifecycle import (
    PROB_SUM_ATOL,
    V3_PREDICTION_SCHEMA,
    MalformedLifecycleRecord,
    MockLifecycleChain,
    PredictionSchema,
    ProvenanceRejected,
    hash_prediction_evidence,
    prediction_evidence_record,
)
from src.mock_chain import MockPureChain
from src.model import build_model_from_config
from src.model_dispatch import EVIDENCE_UNAVAILABLE_V3
from src.modes import UnsupportedModeError, validate_config
from src.validator import Validator

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "v3_integration/runs/v3_smoke_fgat_v3_fedavg_final"
EARLIER_RUN = ROOT / "v3_integration/runs/v3_smoke_fgat_v3_fedavg"
SMOKE_CFG = ROOT / "v3_integration/configs/smoke_fgat_v3_fedavg.yaml"
ARCHIVE = ROOT / "provenance/pre_repair_evidence"
ARCHIVED_V3_RESULTS = [
    ARCHIVE / "tmp_pytest/pytest-0/v3loop0/t/results",
    ARCHIVE / "tmp_pytest/pytest-1/v3loop0/t/results",
    ARCHIVE / "scratchpad/pt_probe/v3loop0/t/results",
]


# ------------------------------------------------------------ fixtures ------

def _ledger(run: Path = RUN) -> dict:
    return json.loads((run / "results/chain_ledger.json").read_text())


def _copy_round(tmp_path: Path, r: int = 1, run: Path = RUN) -> Path:
    d = tmp_path / f"artifacts_r{r}"
    d.mkdir()
    for f in (run / "results/artifacts").glob(f"round{r:03d}_*"):
        shutil.copyfile(f, d / f.name)
    return d


def _chain(ledger: dict, path: Path, r: int = 1, update_hash=None, evidence_hash=None) -> MockPureChain:
    chain = MockPureChain(str(path), num_validators=4, quorum=3)
    for u in ledger["updates"]:
        if u["round"] == r:
            chain.submit_update(r, u["client_id"],
                                (update_hash or {}).get(u["client_id"], u["update_hash"]))
    for g in ledger["globals"]:
        if g["round"] == r:
            chain.submit_global(round_=r, global_model_hash=g["global_model_hash"],
                                aggregation_rule=g["aggregation_rule"], weights=g["weights"],
                                client_update_hashes=g["client_update_hashes"],
                                evidence_hash=(evidence_hash if evidence_hash is not None
                                               else g.get("evidence_hash", "")))
    return chain


def _set_status(art: Path, cid: str, status, r: int = 1) -> str:
    """Rewrite one client's metadata (status=... or _DROP) and return its recommitment."""
    p = art / f"round{r:03d}_{cid}_meta.json"
    meta = json.loads(p.read_text())
    meta.pop("evidence_status", None)
    if status is not _DROP:
        meta["evidence_status"] = status
    p.write_text(json.dumps(meta))
    state = torch.load(art / f"round{r:03d}_{cid}.pt", weights_only=True)
    return hash_update_commitment(state, None, meta)


_DROP = object()
CLIENTS = ("client_00", "client_01", "client_02")


def _verify(art: Path, chain, policy=V3_EVIDENCE_POLICY, r: int = 1, **kw):
    return Validator("v", artifact_dir=str(art), evidence_policy=policy, **kw).verify_round(r, chain)


# ------------------------------------------------- validator, v3 policy ------

@pytest.mark.parametrize("r", [1, 2])
def test_v3_validator_accepts_official_artifacts(tmp_path, r):
    art = _copy_round(tmp_path, r)
    v = _verify(art, _chain(_ledger(), tmp_path / "l.json", r), r=r)
    assert (v.verdict, v.reason, v.weights_source) == ("OK", "hash_match", "derived")


def test_all_clients_omitting_status_is_rejected_not_read_as_historical(tmp_path):
    art = _copy_round(tmp_path)
    rec = {c: _set_status(art, c, _DROP) for c in CLIENTS}
    chain = _chain(_ledger(), tmp_path / "l.json", update_hash=rec)
    v = _verify(art, chain)
    assert (v.verdict, v.reason) == ("REJECT", "evidence_status_missing:client_00")
    # The same recommitted copy passes a validator explicitly built with the
    # historical policy: omission alone does not reveal the mode, so the
    # policy must come from the constructor.
    h = _verify(art, _chain(_ledger(), tmp_path / "l2.json", update_hash=rec),
                policy=HISTORICAL_EVIDENCE_POLICY, require_metadata=True)
    assert h.verdict == "OK"


@pytest.mark.parametrize("status,reason", [
    (_DROP, "evidence_status_missing"),
    (None, "evidence_status_null"),
    ("", "evidence_status_empty"),
    (1, "evidence_status_not_str"),
    (["unavailable:FunctionGATv3_no_node_attribution"], "evidence_status_not_str"),
    ("unavailable:other", "evidence_status_wrong"),
    (EVIDENCE_UNAVAILABLE_V3 + " ", "evidence_status_wrong"),
    ("available", "evidence_status_wrong"),
])
def test_single_client_bad_declaration_rejected_even_if_recommitted(tmp_path, status, reason):
    art = _copy_round(tmp_path)
    rec = _set_status(art, "client_01", status)
    v = _verify(art, _chain(_ledger(), tmp_path / "l.json", update_hash={"client_01": rec}))
    assert (v.verdict, v.reason) == ("REJECT", f"{reason}:client_01")


@pytest.mark.parametrize("status,reason", [
    (None, "evidence_status_null"), ("", "evidence_status_empty"),
    ("unavailable:other", "evidence_status_wrong")])
def test_all_clients_bad_declaration_rejected(tmp_path, status, reason):
    art = _copy_round(tmp_path)
    rec = {c: _set_status(art, c, status) for c in CLIENTS}
    v = _verify(art, _chain(_ledger(), tmp_path / "l.json", update_hash=rec))
    assert (v.verdict, v.reason) == ("REJECT", f"{reason}:client_00")


def test_evidence_file_with_unavailable_declaration_rejected(tmp_path):
    art = _copy_round(tmp_path)
    (art / "round001_client_02_evidence.json").write_text(
        json.dumps({"top_node_ids": [0], "scores": [0.0]}))
    v = _verify(art, _chain(_ledger(), tmp_path / "l.json"))
    assert (v.verdict, v.reason) == ("REJECT", "evidence_present_but_declared_unavailable:client_02")


def test_posted_evidence_hash_with_unavailable_declaration_rejected(tmp_path):
    art = _copy_round(tmp_path)
    v = _verify(art, _chain(_ledger(), tmp_path / "l.json", evidence_hash="ab" * 32))
    assert (v.verdict, v.reason) == ("REJECT", "evidence_hash_without_evidence")


def test_v3_validator_forces_metadata(tmp_path):
    art = _copy_round(tmp_path)
    (art / "round001_client_00_meta.json").unlink()
    v = _verify(art, _chain(_ledger(), tmp_path / "l.json"))        # require_metadata omitted
    assert (v.verdict, v.reason) == ("REJECT", "missing_metadata:client_00")
    assert Validator("v", str(art), evidence_policy=V3_EVIDENCE_POLICY).require_metadata is True
    with pytest.raises(ValueError, match="require_metadata=False is refused"):
        Validator("v", str(art), require_metadata=False, evidence_policy=V3_EVIDENCE_POLICY)


def test_historical_validator_rejects_any_declared_status(tmp_path):
    art = _copy_round(tmp_path)
    v = _verify(art, _chain(_ledger(), tmp_path / "l.json"), policy=HISTORICAL_EVIDENCE_POLICY,
                require_metadata=True)
    assert (v.verdict, v.reason) == ("REJECT", "evidence_status_unexpected:client_00")


def test_policy_cannot_be_omitted_or_forged(tmp_path):
    with pytest.raises(TypeError):
        Validator("v", str(tmp_path))
    with pytest.raises(TypeError):
        FedAvgAggregator()
    forged = EvidencePolicy("function_gat_v3", EVIDENCE_UNAVAILABLE_V3, True)  # equal, not identical
    for bad in (None, "function_gat_v3", forged, {"required_status": None}):
        with pytest.raises(EvidencePolicyError):
            Validator("v", str(tmp_path), evidence_policy=bad)
        with pytest.raises(EvidencePolicyError):
            FedAvgAggregator(evidence_policy=bad)
    for combo in (("function_gat_v3", None, False), ("function_gat_v3", EVIDENCE_UNAVAILABLE_V3, False),
                  ("historical", EVIDENCE_UNAVAILABLE_V3, False), ("other", None, False)):
        with pytest.raises(EvidencePolicyError):
            EvidencePolicy(*combo)


def test_policy_for_run_cross_checks_config_and_model():
    cfg = yaml.safe_load((RUN / "config_used.yaml").read_text())
    v3_model = build_model_from_config(cfg)
    assert policy_for_run(v3_model, True) is V3_EVIDENCE_POLICY
    with pytest.raises(EvidencePolicyError):
        policy_for_run(v3_model, False)
    other = nn.Linear(2, 2)
    assert policy_for_run(other, False) is HISTORICAL_EVIDENCE_POLICY
    with pytest.raises(EvidencePolicyError):
        policy_for_run(other, True)


def test_loop_and_replay_supply_policy_from_trusted_context():
    src = inspect.getsource(fl_loop)
    assert "evidence_policy = policy_for_run(global_model, v3_mode)" in src
    assert src.count("evidence_policy=evidence_policy") == 2          # aggregator + validators
    assert "prediction_schema=V3_PREDICTION_SCHEMA if v3_mode else None" in src
    rsrc = (ROOT / "scripts/v3_integration_replay.py").read_text()
    assert 'policy_for_run(init_model, cfg["dataset"].get("loader") == V3_LOADER)' in rsrc
    assert "evidence_policy=policy" in rsrc


# ------------------------------------------------ aggregator, v3 policy ------

def _upd(cid, status, summary=None):
    return ClientUpdate(client_id=cid, round=1, state_dict={"w": torch.ones(2)}, update_hash="0" * 64,
                        num_samples=1, evidence_summary=summary, evidence_status=status)


def test_v3_aggregator_policy():
    agg = FedAvgAggregator(evidence_policy=V3_EVIDENCE_POLICY)
    ok = agg.aggregate([_upd("a", EVIDENCE_UNAVAILABLE_V3), _upd("b", EVIDENCE_UNAVAILABLE_V3)], 1)
    assert ok.evidence_status == EVIDENCE_UNAVAILABLE_V3 and ok.evidence_hash == ""
    cases = [
        ([_upd("a", None), _upd("b", None)], "evidence_status_missing:a"),          # all omitted
        ([_upd("a", EVIDENCE_UNAVAILABLE_V3), _upd("b", None)], "evidence_status_missing:b"),
        ([_upd("a", EVIDENCE_UNAVAILABLE_V3), _upd("b", "")], "evidence_status_empty:b"),
        ([_upd("a", 7), _upd("b", EVIDENCE_UNAVAILABLE_V3)], "evidence_status_not_str:a"),
        ([_upd("a", "unavailable:x"), _upd("b", "unavailable:x")], "evidence_status_wrong:a"),
        ([_upd("a", EVIDENCE_UNAVAILABLE_V3, {"top_node_ids": [0], "scores": [0.0]})],
         "evidence_present_but_declared_unavailable:a"),
    ]
    for ups, reason in cases:
        with pytest.raises(ValueError, match=f"evidence policy 'function_gat_v3' violated: {reason}$"):
            agg.aggregate(ups, 1)


def test_historical_aggregator_unchanged_and_rejects_declared_status():
    agg = FedAvgAggregator(evidence_policy=HISTORICAL_EVIDENCE_POLICY)
    res = agg.aggregate([_upd("a", None), _upd("b", None)], 1)
    assert res.evidence_status is None
    with pytest.raises(ValueError, match="evidence_status_unexpected:a"):
        agg.aggregate([_upd("a", EVIDENCE_UNAVAILABLE_V3)], 1)


# ------------------------------------------------------ metadata config ------

@pytest.mark.parametrize("section", ["blockchain", "federated", "aggregation", ""])
@pytest.mark.parametrize("value", [False, True, None, "no", 0])
def test_require_metadata_override_rejected(section, value):
    cfg = yaml.safe_load(SMOKE_CFG.read_text())
    (cfg if section == "" else cfg.setdefault(section, {}))["require_metadata"] = value
    with pytest.raises(UnsupportedModeError, match="require_metadata"):
        validate_config(cfg)


@pytest.mark.parametrize("path", [SMOKE_CFG, RUN / "config_used.yaml"])
def test_saved_v3_configs_still_validate(path):
    caveats = validate_config(yaml.safe_load(path.read_text()))
    assert any("FunctionGATv3" in c or "attribution" in c for c in caveats)


# ------------------------------------------------- golden hashes ---------

# Produced by the PRE-repair source (provenance/v3_guard_repair_pre/source_tree.tar,
# extracted and run on the fixed inputs below); the repaired source must agree.
GOLDEN = {
    "commit_hist_gat": "2793c573d9354418e2471113a0d4522ca502465362ec2c78b28d8851f4a0db64",
    "commit_hist_token": "96ad618fc4827a79c97aa22446fc886f5b86ae3c2cfb9fd3b0975104fc6137ed",
    "commit_v3": "c10afa37f345f4f938799f4b0adda6c58ed090eb40933e540d3ac7879fd5d609",
    "evidence": "07cfbe4d9f50d33279d430bf4d5d929865d07cefac208b0f13382d944881490a",
    "pred_hist": "83f252425bc2c996b9fa676c20a8c0f1c8b3aa7cfe5d58f268314709a6562452",
    "pred_v3": "065b5f75446c09f342f7cbb9cdc1a442c0565ad4e9cbbe5daa9a5c495149b599",
    "state": "dc694f857a08f1c85069ff6faa84bc27227184045fedd102250526295d8c39b1",
}


def test_golden_hashes_unchanged():
    st = {"a.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4) / 7,
          "b.bias": torch.tensor([1.5, -2.0])}
    ev = {"top_node_ids": [3, 1, 2], "scores": [0.5, 0.25, 0.125]}
    hm = {"client_id": "client_00", "round": 1, "num_samples": 17}
    vm = dict(hm, evidence_status=EVIDENCE_UNAVAILABLE_V3)
    ident = {"state_digest": "cd" * 32, "accepted_round": 1, "origin": "aggregated",
             "raw_state_sha256": "ef" * 32, "init_checkpoint_sha256": None}
    hr = prediction_evidence_record("fid_x", 1, "cd" * 32, 2, [0.1, 0.2, 0.6, 0.1], ev)
    vr = prediction_evidence_record("fid_x", 1, "cd" * 32, 0, [0.4, 0.3, 0.2, 0.1], None, ident,
                                    EVIDENCE_UNAVAILABLE_V3)
    got = {"state": hash_state_dict(st), "evidence": hash_evidence(ev),
           "commit_hist_gat": hash_update_commitment(st, ev, hm),
           "commit_hist_token": hash_update_commitment(st, None, hm),
           "commit_v3": hash_update_commitment(st, None, vm),
           "pred_hist": hash_prediction_evidence(hr), "pred_v3": hash_prediction_evidence(vr)}
    assert got == GOLDEN


def test_official_v3_commitments_reproduce_from_artifact_copies(tmp_path):
    ledger = _ledger()
    for r in (1, 2):
        art = _copy_round(tmp_path, r)
        for u in (u for u in ledger["updates"] if u["round"] == r):
            meta = json.loads((art / f"round{r:03d}_{u['client_id']}_meta.json").read_text())
            assert meta["evidence_status"] == EVIDENCE_UNAVAILABLE_V3
            state = torch.load(art / f"round{r:03d}_{u['client_id']}.pt", weights_only=True)
            assert hash_update_commitment(state, None, meta) == u["update_hash"]


# ----------------------------------------- original v3 run via the replay ------

@pytest.mark.parametrize("run", [RUN, EARLIER_RUN], ids=["final", "earlier"])
def test_replay_interprets_original_v3_run_under_explicit_policy(tmp_path, run):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import v3_integration_replay as replay
    finally:
        sys.path.pop(0)
    out = tmp_path / "replay.json"
    replay.main(str(run), str(out))
    rep = json.loads(out.read_text())
    assert rep["evidence_policy"] == "function_gat_v3"
    for r in rep["rounds"]:
        assert r["evidence_policy_problems"] == []
        assert r["policy_validator_verdict"]["verdict"] == "OK"
        assert r["policy_validator_verdict"]["recomputed_hash_equals_posted"]
        assert r["replay_equals_posted_finalized_installed_csv"]
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        replay.main(str(run), str(out))


# ------------------------------------------------- prediction schema ------

def _archived(results: Path, tmp_path: Path):
    """Copies of an archived run's prediction records and lifecycle entries."""
    d = tmp_path / "archived"
    d.mkdir(exist_ok=True)
    for name in ("prediction_records.jsonl", "vuln_lifecycle.json"):
        shutil.copyfile(results / name, d / name)
    recs = [json.loads(l) for l in (d / "prediction_records.jsonl").read_text().splitlines()]
    lc = json.loads((d / "vuln_lifecycle.json").read_text())
    return recs, lc


def _store(tmp_path, name="lc.json", schema=V3_PREDICTION_SCHEMA):
    return MockLifecycleChain(str(tmp_path / name), prediction_schema=schema)


def _report(store, entry, record, *, vuln_class=None, evidence_hash=None, rehash=True):
    """Report `record` against `entry`; the digest is recomputed after mutation."""
    peh = hash_prediction_evidence(record) if rehash else entry["prediction_evidence_hash"]
    return store.report_vuln(
        contract_hash=entry["contract_hash"],
        vuln_class=entry["vuln_class"] if vuln_class is None else vuln_class,
        evidence_hash=entry["evidence_hash"] if evidence_hash is None else evidence_hash,
        round_=entry["round"], confidence=entry["confidence"], function_id=entry["function_id"],
        model_hash=entry["model_hash"], contract_version_hash=entry.get("contract_version_hash", ""),
        prediction_evidence_hash=peh, prediction_record=record)


@pytest.fixture
def base(tmp_path):
    recs, lc = _archived(ARCHIVED_V3_RESULTS[1], tmp_path)
    w = recs[0]
    return lc[w["entry_id"]], w["record"]


@pytest.mark.parametrize("results", ARCHIVED_V3_RESULTS, ids=["pytest-0", "pytest-1", "pt_probe"])
def test_archived_v3_records_accepted_under_explicit_schema(tmp_path, results):
    recs, lc = _archived(results, tmp_path)
    store = _store(tmp_path)
    for w in recs:
        assert hash_prediction_evidence(w["record"]) == w["prediction_evidence_hash"]
        eid = _report(store, lc[w["entry_id"]], w["record"], rehash=False)
        assert eid == w["entry_id"]
    assert len(store.entries) == len(recs) == 60
    assert {e.vuln_class for e in store.entries.values()} == {0}      # class 0 stays valid


def _assert_rejected(tmp_path, entry, record, match, **kw):
    store = _store(tmp_path, "rej.json")
    before = copy.deepcopy(record)
    with pytest.raises(MalformedLifecycleRecord, match=match):
        _report(store, entry, record, **kw)
    assert store.entries == {}
    assert json.loads((tmp_path / "rej.json").read_text()) == {}       # nothing stored
    assert json.dumps(record, sort_keys=True) == json.dumps(before, sort_keys=True)  # not normalised


@pytest.mark.parametrize("cls", [4, -1, 7, True, False, 1.0, 0.0, "0", None])
def test_invalid_class_rejected(tmp_path, base, cls):
    entry, rec = base
    rec = dict(rec, pred_class=cls)
    _assert_rejected(tmp_path, entry, rec, "must be an int in 0..3", vuln_class=cls)


def test_entry_and_record_class_must_agree(tmp_path, base):
    entry, rec = base
    rec = dict(rec, pred_class=1, probs=[0.1, 0.7, 0.1, 0.1])
    _assert_rejected(tmp_path, entry, rec, "differs from entry vuln_class", vuln_class=2)


@pytest.mark.parametrize("probs,match", [
    ([0.5, 0.5, 0.0], "exactly 4"),
    ([0.2, 0.2, 0.2, 0.2, 0.2], "exactly 4"),
    ([], "exactly 4"),
    ("0.25,0.25,0.25,0.25", "exactly 4"),
    ({"0": 1.0}, "exactly 4"),
    (None, "exactly 4"),
    ([float("nan"), 0.5, 0.25, 0.25], "NaN or infinity"),
    ([float("inf"), 0.0, 0.0, 0.0], "NaN or infinity"),
    ([1.0, float("-inf"), 0.0, 0.0], "NaN or infinity"),
    ([1.2, -0.1, -0.05, -0.05], r"outside \[0, 1\]"),
    ([0.5, 0.6, -0.1, 0.0], r"outside \[0, 1\]"),
    ([1.0000001, 0.0, 0.0, 0.0], r"outside \[0, 1\]"),
    ([0.9, 0.0, 0.0, 0.0], "sum to"),
    ([0.4, 0.3, 0.2, 0.2], "sum to"),
    ([0.25 + 2e-5, 0.25, 0.25, 0.25], "sum to"),
    ([True, False, False, False], "non-numeric or bool"),
    (["0.7", 0.1, 0.1, 0.1], "non-numeric or bool"),
    ([None, 0.5, 0.25, 0.25], "non-numeric or bool"),
    ([0.1, 0.7, 0.1, 0.1], "does not index a maximal probability"),
])
def test_invalid_probability_vectors_rejected(tmp_path, base, probs, match):
    entry, rec = base                     # entry and record class 0
    _assert_rejected(tmp_path, entry, dict(rec, probs=probs), match)


@pytest.mark.parametrize("change,match", [
    ({"evidence_status": "unavailable:other"}, "evidence_status must be"),
    ({"evidence_status": None}, "evidence_status must be"),
    ({"evidence_status": ""}, "evidence_status must be"),
    ({"evidence": {"top_node_ids": [0], "scores": [0.0]}}, "carries evidence"),
])
def test_record_evidence_declaration_checked(tmp_path, base, change, match):
    entry, rec = base
    _assert_rejected(tmp_path, entry, dict(rec, **change), match)


def test_record_without_evidence_status_rejected(tmp_path, base):
    entry, rec = base
    rec = {k: v for k, v in rec.items() if k != "evidence_status"}
    _assert_rejected(tmp_path, entry, rec, "evidence_status must be")


def test_entry_evidence_hash_with_unavailable_evidence_rejected(tmp_path, base):
    entry, rec = base
    _assert_rejected(tmp_path, entry, rec, "entry evidence_hash is set", evidence_hash="ab" * 32)


def test_existing_digest_and_provenance_checks_kept(tmp_path, base):
    entry, rec = base
    bad = dict(rec, probs=[0.4, 0.3, 0.2, 0.1])                  # valid vector, stale digest
    _assert_rejected(tmp_path, entry, bad, "not the hash of the prediction record", rehash=False)
    _assert_rejected(tmp_path, entry, dict(rec, function_id="other"), "prediction record function_id")
    _assert_rejected(tmp_path, entry, dict(rec, model_hash="00" * 32), "prediction record model_hash")
    ident = dict(rec["model_identity"], accepted_round=rec["model_identity"]["accepted_round"] + 1)
    _assert_rejected(tmp_path, entry, dict(rec, model_identity=ident), "accepted_round")
    _assert_rejected(tmp_path, entry, dict(rec, contract_source_sha256="11" * 32),
                     "contract_source_sha256 differs")


def _valid(entry, rec, cls, probs):
    return dict(entry, vuln_class=cls), dict(rec, pred_class=cls, probs=probs)


def test_float32_softmax_vectors_accepted(tmp_path, base):
    entry, rec = base
    gen = torch.Generator().manual_seed(0)
    logits = [torch.randn(4, generator=gen) * s for s in (0.1, 1.0, 5.0, 30.0) for _ in range(25)]
    logits += [torch.tensor([30.0, -30.0, 0.0, 5.0]), torch.tensor([0.0, 0.0, 0.0, 1e-3])]
    n = 0
    for i, lg in enumerate(logits):
        p32 = torch.softmax(lg.to(torch.float32), dim=0)
        cls = int(p32.argmax())
        for probs in ([float(v) for v in p32],                                 # raw float32
                      [round(float(v), 6) for v in p32]):                      # as recorded
            store = _store(tmp_path, f"ok_{i}_{n}.json")
            e, r = _valid(entry, rec, cls, probs)
            assert abs(math.fsum(probs) - 1.0) <= PROB_SUM_ATOL
            _report(store, e, r)
            n += 1
    assert n == 2 * len(logits)


@pytest.mark.parametrize("probs,ok,bad", [
    ([0.4, 0.4, 0.1, 0.1], [0, 1], [2, 3]),
    ([0.25, 0.25, 0.25, 0.25], [0, 1, 2, 3], []),
    ([0.3, 0.3, 0.3, 0.1], [0, 1, 2], [3]),
    ([round(0.3000004, 6), round(0.3000001, 6), 0.2, 0.2], [0, 1], [2]),   # tie created by rounding
])
def test_documented_tie_rule(tmp_path, base, probs, ok, bad):
    entry, rec = base
    for cls in ok:
        e, r = _valid(entry, rec, cls, probs)
        _report(_store(tmp_path, f"tie_ok_{cls}.json"), e, r)
    for cls in bad:
        e, r = _valid(entry, rec, cls, probs)
        _assert_rejected(tmp_path, e, r, "does not index a maximal probability", vuln_class=cls)


def test_schema_comes_from_constructor_only(tmp_path, base):
    entry, rec = base
    with pytest.raises(TypeError, match="PredictionSchema"):
        MockLifecycleChain(str(tmp_path / "x.json"), prediction_schema={"num_classes": 4})
    # A store built without a schema keeps the historical checks only; the
    # record cannot opt itself into or out of the schema.
    hist = MockLifecycleChain(str(tmp_path / "hist.json"))
    _report(hist, entry, dict(rec, probs=[0.9, 0.0, 0.0, 0.0], prediction_schema=None))
    assert len(hist.entries) == 1
    assert V3_PREDICTION_SCHEMA == PredictionSchema(4, EVIDENCE_UNAVAILABLE_V3)
    assert V3_PREDICTION_SCHEMA.prob_sum_atol == 1e-5


def test_malformed_and_provenance_rejections_stay_distinct():
    assert not issubclass(MalformedLifecycleRecord, ProvenanceRejected)
    assert not issubclass(ProvenanceRejected, MalformedLifecycleRecord)
    assert issubclass(MalformedLifecycleRecord, ValueError) and issubclass(ProvenanceRejected, ValueError)


# ------------------------------------------------ exposure bookkeeping ------

class _StubOpt:
    """zero_grad/step bookkeeping only: step() never changes a parameter."""

    def __init__(self, fail_on: int | None = None):
        self.steps, self.fail_on = 0, fail_on

    def zero_grad(self):
        pass

    def step(self):
        if self.fail_on is not None and self.steps + 1 == self.fail_on:
            raise RuntimeError("stub failure")
        self.steps += 1


class _StubModel(nn.Module):
    def __init__(self, bn: bool = False):
        super().__init__()
        self.lin = nn.Linear(3, 4)
        if bn:
            self.bn = nn.BatchNorm1d(4)

    def forward(self, x, edge_index, batch):
        from torch_geometric.nn import global_mean_pool
        return self.lin(global_mean_pool(x, batch)), {"top_node_ids": [], "scores": []}


class _DS:
    def __init__(self, n):
        self.entries = [{"function_id": f"fid_{i}", "model_input_sha256": f"{i:02x}" * 32,
                         "label": i % 4} for i in range(n)]
        self.data = [Data(x=torch.full((2, 3), float(i)), edge_index=torch.zeros(2, 0, dtype=torch.long),
                          y=torch.tensor([e["label"]]), function_id=e["function_id"])
                     for i, e in enumerate(self.entries)]

    def __len__(self):
        return len(self.entries)


def _client(tmp_path, ds, **kw):
    c = FederatedClient("client_03", ds, local_epochs=1, batch_size=2, learning_rate=0.0,
                        device=torch.device("cpu"), artifact_dir=str(tmp_path / "art"),
                        model_type="gat", **kw)
    c._steps, c._examples, c._exposure_round, c._exposure_epoch = 0, 0, 5, 1
    return c


def _batches(ds, order, size):
    picked = [ds.data[i] for i in order]
    return [Batch.from_data_list(picked[i:i + size]) for i in range(0, len(picked), size)]


def _run_epoch(c, model, loader, opt):
    before = {k: v.clone() for k, v in model.state_dict().items()}
    c._train_one_epoch(model, loader, opt, nn.CrossEntropyLoss())
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_completed_exposure_records_match_batches_in_hand(tmp_path):
    ds = _DS(6)
    order = [4, 1, 5, 0, 3, 2]
    c, m, opt = _client(tmp_path, ds), _StubModel(), _StubOpt()
    rng = (torch.get_rng_state(), random.getstate(), np.random.get_state())
    _run_epoch(c, m, _batches(ds, order, 2), opt)
    assert torch.equal(rng[0], torch.get_rng_state()) and rng[1] == random.getstate()
    assert np.array_equal(rng[2][1], np.random.get_state()[1]) and rng[2][2] == np.random.get_state()[2]
    log = c.exposure_log
    assert [r["status"] for r in log] == ["completed"] * 3 and opt.steps == c._steps == 3
    for k, r in enumerate(log):
        ids = order[2 * k: 2 * k + 2]
        assert r["schema"] == EXPOSURE_SCHEMA
        assert (r["client_id"], r["round"], r["epoch"], r["local_step"]) == ("client_03", 5, 1, k + 1)
        assert r["function_ids"] == [f"fid_{i}" for i in ids]
        assert r["model_input_sha256"] == [f"{i:02x}" * 32 for i in ids]
        assert r["labels"] == [i % 4 for i in ids] and r["batch_size"] == 2
        assert sum(r["class_counts"].values()) == 2 and r["dataset_indices"] is None
        assert r["label_flip_applied"] is False and "error" not in r


def test_step_cap_and_singleton_are_not_completed(tmp_path):
    ds = _DS(5)
    c, opt = _client(tmp_path, ds), _StubOpt()
    c.max_steps_per_round = 2
    _run_epoch(c, _StubModel(), _batches(ds, [0, 1, 2, 3, 4, 0, 1], 2), opt)
    assert [r["status"] for r in c.exposure_log] == ["completed", "completed", "discarded_budget_exhausted"]
    assert opt.steps == c._steps == 2
    ds = _DS(3)
    c2, opt2 = _client(tmp_path, ds), _StubOpt()
    _run_epoch(c2, _StubModel(bn=True), _batches(ds, [0, 1, 2], 2), opt2)
    assert [r["status"] for r in c2.exposure_log] == ["completed", "skipped_singleton"]
    assert c2.exposure_log[1]["function_ids"] == ["fid_2"] and c2.skipped_singleton_batches == 1


def test_failed_step_recorded_separately_and_reraised(tmp_path):
    ds = _DS(4)
    c, opt = _client(tmp_path, ds), _StubOpt(fail_on=2)
    with pytest.raises(RuntimeError, match="stub failure"):
        _run_epoch(c, _StubModel(), _batches(ds, [3, 2, 1, 0], 2), opt)
    st = [r["status"] for r in c.exposure_log]
    assert st == ["completed", "failed"] and c._steps == 1
    f = c.exposure_log[1]
    assert f["function_ids"] == ["fid_1", "fid_0"] and f["local_step"] == 1
    assert f["error"].startswith("RuntimeError: stub failure")


def test_label_flip_records_dataset_labels(tmp_path):
    ds = _DS(4)
    c = _client(tmp_path, ds, is_malicious=True, attack_type="label_flip")
    _run_epoch(c, _StubModel(), _batches(ds, [0, 1, 2, 3], 2), _StubOpt())
    assert [r["labels"] for r in c.exposure_log] == [[0, 1], [2, 3]]
    assert all(r["label_flip_applied"] for r in c.exposure_log)


def test_historical_dataset_without_ids_records_none(tmp_path):
    ds = _DS(2)
    for d in ds.data:
        del d.function_id
    ds.entries = [{"graph_id": f"g{i}", "label": e["label"]} for i, e in enumerate(ds.entries)]
    c = _client(tmp_path, ds)
    _run_epoch(c, _StubModel(), _batches(ds, [1, 0], 2), _StubOpt())
    r = c.exposure_log[0]
    assert r["function_ids"] is None and r["model_input_sha256"] is None and r["labels"] == [1, 0]


def test_loop_writes_exposure_even_when_a_step_raises():
    src = inspect.getsource(fl_loop)
    i = src.index("update = client.train_one_round(global_state, local_model, round_idx)")
    window = src[i - 40: i + 500]
    assert "try:" in window and "finally:" in window and "batch_exposure.jsonl" in window
    assert "client.exposure_log" in window
    assert "self.exposure_log = []" in inspect.getsource(client_mod.FederatedClient.train_one_round)
