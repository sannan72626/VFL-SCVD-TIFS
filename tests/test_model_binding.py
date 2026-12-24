"""Accepted-model installation, prediction binding and lifecycle provenance.

Fresh synthetic states and temporary mock ledgers only: no optimizer steps,
no training data, no val/test data, no blockchain transactions.
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch

from src import model_binding as mb
from src.aggregator import FedAvgAggregator
from src.client import ClientUpdate
from src.gat_model import FunctionGAT
from src.gat_model_v3 import FunctionGATv3
from src.hashing import hash_state_dict
from src.lifecycle import (
    BASIS_CALLER_QUORUM,
    BASIS_FINALIZATION_RECORD,
    PROVENANCE_REJECTED,
    PROVENANCE_UNVERIFIED,
    PROVENANCE_VERIFIED,
    LifecycleState,
    MalformedLifecycleRecord,
    MockLifecycleChain,
    ProvenanceRejected,
    hash_prediction_evidence,
    prediction_evidence_record,
)
from src.mock_chain import MockPureChain, RoundOutcome
from src.evidence_policy import HISTORICAL_EVIDENCE_POLICY

C_HASH = "ab" * 32


def _v3(seed: int = 0) -> FunctionGATv3:
    torch.manual_seed(seed)
    return FunctionGATv3(node_feature_dim=8, num_relations=3, hidden_dim=16, num_heads=2,
                         num_layers=2, norm="groupnorm", norm_groups=4)


def _bn(seed: int = 0) -> FunctionGAT:
    torch.manual_seed(seed)
    return FunctionGAT(node_feature_dim=8, hidden_dim=16, num_heads=2)


def _outcome(round_: int, accepted: str | None, finalized: bool = True, num_ok: int = 3):
    return RoundOutcome(round_, finalized, accepted, num_ok, 0, 0.0)


def _candidate(factory, seed: int) -> dict[str, torch.Tensor]:
    return mb.snapshot_state(factory(seed).state_dict())


def _graph(n: int = 5):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(n, 8, generator=g)
    ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    et = torch.tensor([0, 1, 2, 0])
    return x, ei, et, torch.zeros(n, dtype=torch.long)


# ---- installation -----------------------------------------------------------

def test_groupnorm_v3_candidate_is_installed_exactly():
    init = mb.initial_identity(mb.snapshot_state(_v3(0).state_dict()))
    cand = _candidate(_v3, 1)
    accepted = hash_state_dict(cand)
    r = mb.install_candidate(lambda: _v3(99), cand, _outcome(1, accepted), init, 1)
    assert r.installed, r.reasons
    assert r.identity.state_digest == accepted
    assert r.identity.accepted_round == 1 and r.identity.origin == mb.ORIGIN_ACCEPTED_ROUND
    assert mb.compare_states_exact(cand, mb.snapshot_state(r.model.state_dict())) == []
    assert r.identity.raw_state_sha256 == mb.raw_state_digest(cand)
    assert not [k for k, _ in r.model.named_buffers()]     # GroupNorm: no buffers
    x, ei, et, b = _graph()
    with mb.bound_inference(r.model, r.identity):
        r.model(x, ei, et, b)


@pytest.mark.parametrize("accepted", ["ff" * 32, "", None, "not-hex", "AB" * 32])
def test_wrong_or_empty_accepted_digest_is_not_installed(accepted):
    init = mb.initial_identity(mb.snapshot_state(_v3(0).state_dict()))
    r = mb.install_candidate(lambda: _v3(0), _candidate(_v3, 1), _outcome(1, accepted), init, 1)
    assert r.status == mb.FAILED and r.model is None and r.state is None
    assert r.identity is init


def test_unfinalized_round_is_not_installed():
    init = mb.initial_identity(mb.snapshot_state(_v3(0).state_dict()))
    cand = _candidate(_v3, 1)
    r = mb.install_candidate(lambda: _v3(0), cand,
                             _outcome(1, hash_state_dict(cand), finalized=False), init, 1)
    assert r.status == mb.NOT_FINALIZED and r.identity is init and r.model is None


def test_finalization_record_for_another_round_is_not_installed():
    init = mb.initial_identity(mb.snapshot_state(_v3(0).state_dict()))
    cand = _candidate(_v3, 1)
    r = mb.install_candidate(lambda: _v3(0), cand, _outcome(2, hash_state_dict(cand)), init, 1)
    assert r.status == mb.FAILED and r.identity is init


def test_first_round_rejection_keeps_initialisation_identity():
    init = mb.initial_identity(mb.snapshot_state(_v3(0).state_dict()))
    assert init.accepted_round is None and init.origin == mb.ORIGIN_INIT_RANDOM
    r = mb.install_candidate(lambda: _v3(0), _candidate(_v3, 1),
                             _outcome(1, None, finalized=False), init, 1)
    assert r.identity.accepted_round is None
    assert r.identity.origin == mb.ORIGIN_INIT_RANDOM
    assert r.attempted_round == 1 and r.candidate_digest != init.state_digest
    ck = mb.initial_identity(mb.snapshot_state(_v3(0).state_dict()), "12" * 32)
    assert ck.origin == mb.ORIGIN_INIT_CHECKPOINT and ck.accepted_round is None
    assert ck.init_checkpoint_sha256 == "12" * 32 != ck.state_digest


def test_rejected_round_retains_previous_accepted_identity():
    init = mb.initial_identity(mb.snapshot_state(_v3(0).state_dict()))
    c1 = _candidate(_v3, 1)
    r1 = mb.install_candidate(lambda: _v3(0), c1, _outcome(1, hash_state_dict(c1)), init, 1)
    assert r1.installed
    c2 = _candidate(_v3, 2)
    r2 = mb.install_candidate(lambda: _v3(0), c2, _outcome(2, "ee" * 32), r1.identity, 2)
    assert r2.status == mb.FAILED
    assert r2.identity is r1.identity and r2.identity.accepted_round == 1
    assert r2.candidate_digest == hash_state_dict(c2) != r2.identity.state_digest


def test_loaded_state_must_equal_candidate_even_if_digest_matches():
    """A digest match alone is not enough: hash_state_dict casts to float32."""
    model = _v3(0)
    cand = _candidate(_v3, 1)
    name = next(iter(cand))
    cand[name] = cand[name].to(torch.float64)          # same float32 digest
    accepted = hash_state_dict(cand)
    assert accepted == hash_state_dict(_candidate(_v3, 1))
    init = mb.initial_identity(mb.snapshot_state(model.state_dict()))
    r = mb.install_candidate(lambda: _v3(0), cand, _outcome(1, accepted), init, 1)
    assert r.status == mb.FAILED and any("dtype" in x for x in r.reasons)


# ---- BatchNorm compatibility --------------------------------------------------

def test_batchnorm_fedavg_candidate_is_rejected_not_repaired():
    """FedAvg keeps its float32 semantics; installation refuses the result."""
    states = []
    for i, nbt in enumerate((4, 7, 2)):
        s = _candidate(_bn, i)
        for k in s:
            if k.endswith("num_batches_tracked"):
                s[k] = torch.tensor(nbt, dtype=torch.long)
        states.append(s)
    ups = [ClientUpdate(f"c{i}", 1, s, "", 10 * (i + 1)) for i, s in enumerate(states)]
    agg = FedAvgAggregator(evidence_policy=HISTORICAL_EVIDENCE_POLICY).aggregate(ups, 1)
    nbt = [k for k in agg.global_state if k.endswith("num_batches_tracked")]
    assert nbt and all(agg.global_state[k].dtype == torch.float32 for k in nbt)
    init = mb.initial_identity(mb.snapshot_state(_bn(0).state_dict()))
    r = mb.install_candidate(lambda: _bn(0), agg.global_state,
                             _outcome(1, agg.actual_hash), init, 1)
    assert r.status == mb.FAILED and r.identity is init
    assert any("num_batches_tracked: dtype torch.float32 -> torch.int64" in x for x in r.reasons)


def test_batchnorm_state_with_native_dtypes_installs():
    cand = _candidate(_bn, 1)
    init = mb.initial_identity(mb.snapshot_state(_bn(0).state_dict()))
    r = mb.install_candidate(lambda: _bn(0), cand, _outcome(1, hash_state_dict(cand)), init, 1)
    assert r.installed, r.reasons


# ---- prediction binding -------------------------------------------------------

def test_mutation_after_install_is_detected_before_inference():
    cand = _candidate(_v3, 1)
    r = mb.install_candidate(lambda: _v3(0), cand, _outcome(1, hash_state_dict(cand)),
                             mb.initial_identity(cand), 1)
    with torch.no_grad():
        next(r.model.parameters()).add_(1e-3)
    with pytest.raises(mb.ModelBindingError):
        with mb.bound_inference(r.model, r.identity):
            pass


def test_mutation_during_inference_is_detected_on_exit_and_records_are_withheld():
    cand = _candidate(_v3, 1)
    r = mb.install_candidate(lambda: _v3(0), cand, _outcome(1, hash_state_dict(cand)),
                             mb.initial_identity(cand), 1)
    x, ei, et, b = _graph()
    released = []
    pending = []
    with pytest.raises(mb.ModelBindingError):
        with mb.bound_inference(r.model, r.identity):
            pending.append(r.model(x, ei, et, b)[0])
            next(r.model.parameters()).add_(1e-3)
        released.extend(pending)        # not reached
    assert released == []


# ---- lifecycle provenance -----------------------------------------------------

def _chain(tmp, round_: int, accepted: str, ok: int = 3, reject: int = 0, quorum: int = 2):
    chain = MockPureChain(os.path.join(tmp, "ledger.json"), num_validators=ok + reject,
                          quorum=quorum)
    for i in range(ok):
        chain.submit_verdict(round_, f"v{i}", "OK", accepted, accepted)
    for i in range(reject):
        chain.submit_verdict(round_, f"r{i}", "REJECT", "00" * 32, accepted)
    chain.finalize_round(round_)
    return chain


def _report(lc, model_hash, round_=1, **over):
    rec = prediction_evidence_record("fn_a", round_, model_hash, 2, [0.1, 0.2, 0.6, 0.1],
                                     {"top_node_ids": [1]},
                                     model_identity={"state_digest": model_hash,
                                                     "accepted_round": round_})
    rec["contract_source_sha256"] = C_HASH
    args = dict(contract_hash=C_HASH, vuln_class=2, evidence_hash="", round_=round_,
                confidence=60.0, function_id="fn_a", model_hash=model_hash,
                contract_version_hash=C_HASH,
                prediction_evidence_hash=hash_prediction_evidence(rec), prediction_record=rec)
    args.update(over)
    return lc.report_vuln(**args)


def test_finalized_matching_entry_is_provenance_verified_with_backend_quorum():
    with tempfile.TemporaryDirectory() as tmp:
        m = "cd" * 32
        chain = _chain(tmp, 1, m, ok=3, reject=1)
        lc = MockLifecycleChain(os.path.join(tmp, "lc.json"), finalization_source=chain)
        eid = _report(lc, m)
        lc.verify_vuln(eid)
        e = lc.entries[eid]
        assert e.state == LifecycleState.VERIFIED and e.quorum_count == 3
        assert e.provenance_status == PROVENANCE_VERIFIED
        assert e.verification_basis == BASIS_FINALIZATION_RECORD
        reloaded = MockLifecycleChain(os.path.join(tmp, "lc.json")).entries[eid]
        assert reloaded.provenance_status == PROVENANCE_VERIFIED


def test_fabricated_caller_quorum_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        m = "cd" * 32
        lc = MockLifecycleChain(os.path.join(tmp, "lc.json"),
                                finalization_source=_chain(tmp, 1, m, ok=2))
        eid = _report(lc, m)
        with pytest.raises(MalformedLifecycleRecord, match="quorum_count 7"):
            lc.verify_vuln(eid, 7)
        assert lc.entries[eid].state == LifecycleState.REPORTED
        lc.verify_vuln(eid, 2)                     # agreeing count is accepted
        assert lc.entries[eid].quorum_count == 2


def test_model_hash_differing_from_accepted_digest_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        lc = MockLifecycleChain(os.path.join(tmp, "lc.json"),
                                finalization_source=_chain(tmp, 1, "cd" * 32))
        eid = _report(lc, "ee" * 32)
        with pytest.raises(ProvenanceRejected, match="accepted digest"):
            lc.verify_vuln(eid)
        e = lc.entries[eid]
        assert e.state == LifecycleState.REPORTED
        assert e.provenance_status == PROVENANCE_REJECTED and e.quorum_count == 0


@pytest.mark.parametrize("round_", [1, 99])
def test_unfinalized_or_unknown_round_is_rejected(round_):
    with tempfile.TemporaryDirectory() as tmp:
        m = "cd" * 32
        chain = _chain(tmp, 1, m, ok=1, reject=2, quorum=2)     # round 1 not finalized
        assert not chain.get_outcomes(1)[0].finalized
        lc = MockLifecycleChain(os.path.join(tmp, "lc.json"), finalization_source=chain)
        eid = _report(lc, m, round_=round_)
        with pytest.raises(ProvenanceRejected):
            lc.verify_vuln(eid)
        assert lc.entries[eid].state == LifecycleState.REPORTED


def test_duplicate_finalization_records_are_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        m = "cd" * 32
        chain = _chain(tmp, 1, m)
        chain.finalize_round(1)
        lc = MockLifecycleChain(os.path.join(tmp, "lc.json"), finalization_source=chain)
        eid = _report(lc, m)
        with pytest.raises(ProvenanceRejected, match="2 finalization records"):
            lc.verify_vuln(eid)


@pytest.mark.parametrize("over", [
    {"model_hash": ""},
    {"prediction_evidence_hash": ""},
    {"contract_hash": ""},
    {"model_hash": "zz" * 32},
    {"prediction_record": None},
])
def test_empty_or_missing_hashes_are_malformed_and_not_stored(over):
    with tempfile.TemporaryDirectory() as tmp:
        lc = MockLifecycleChain(os.path.join(tmp, "lc.json"),
                                finalization_source=_chain(tmp, 1, "cd" * 32))
        over = dict(over)
        model_hash = over.pop("model_hash", "cd" * 32)   # record and entry agree on it
        with pytest.raises(MalformedLifecycleRecord):
            _report(lc, model_hash, **over)
        assert lc.entries == {}


@pytest.mark.parametrize("field,value", [
    ("function_id", "fn_other"), ("round", 2), ("model_hash", "ee" * 32),
    ("pred_class", 1), ("contract_source_sha256", "00" * 32),
    ("model_identity", {"state_digest": "ee" * 32, "accepted_round": 1}),
    ("model_identity", {"state_digest": "cd" * 32, "accepted_round": 5}),
])
def test_entry_and_prediction_record_disagreement_is_malformed(field, value):
    with tempfile.TemporaryDirectory() as tmp:
        m = "cd" * 32
        lc = MockLifecycleChain(os.path.join(tmp, "lc.json"),
                                finalization_source=_chain(tmp, 1, m))
        rec = prediction_evidence_record("fn_a", 1, m, 2, [0.1, 0.2, 0.6, 0.1], None,
                                         model_identity={"state_digest": m, "accepted_round": 1})
        rec["contract_source_sha256"] = C_HASH
        rec[field] = value
        with pytest.raises(MalformedLifecycleRecord):
            # the hash is of the (altered) record, so only the field check can fail
            _report(lc, m, prediction_record=rec,
                    prediction_evidence_hash=hash_prediction_evidence(rec))
        assert lc.entries == {}


def test_prediction_evidence_hash_must_be_the_record_hash():
    with tempfile.TemporaryDirectory() as tmp:
        lc = MockLifecycleChain(os.path.join(tmp, "lc.json"),
                                finalization_source=_chain(tmp, 1, "cd" * 32))
        with pytest.raises(MalformedLifecycleRecord, match="not the hash"):
            _report(lc, "cd" * 32, prediction_evidence_hash="11" * 32)


def test_store_without_backend_marks_entries_unverified():
    with tempfile.TemporaryDirectory() as tmp:
        lc = MockLifecycleChain(os.path.join(tmp, "lc.json"))
        eid = lc.report_vuln(C_HASH, 1, "", 1, 90.0, function_id="f", model_hash="cd" * 32)
        lc.verify_vuln(eid, 3)
        e = lc.entries[eid]
        assert e.state == LifecycleState.VERIFIED
        assert e.provenance_status == PROVENANCE_UNVERIFIED
        assert e.verification_basis == BASIS_CALLER_QUORUM


def test_record_without_identity_hashes_as_before():
    old = {"function_id": "fn", "round": 1, "model_hash": "cd" * 32, "pred_class": 2,
           "probs": [0.1, 0.2, 0.6, 0.1], "evidence": None}
    rec = prediction_evidence_record("fn", 1, "cd" * 32, 2, [0.1, 0.2, 0.6, 0.1], None)
    assert hash_prediction_evidence(rec) == hash_prediction_evidence(old)
