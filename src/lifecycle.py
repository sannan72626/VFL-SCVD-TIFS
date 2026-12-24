"""Vulnerability lifecycle tracking for the FL-SCVD simulation.

MockLifecycleChain mirrors the VulnLifecycle.sol state machine in a
JSON-backed in-process store. The FL loop always uses this mock: no
lifecycle transaction is sent during training. PureChainAdapter and
EthereumAdapter expose report/verify calls against the contract, but the
reported PureChain lifecycle entries were replayed from a mock JSON file
after training (scripts/deploy_lifecycle_purechain.py).

Entries created with function_id/model_hash bind a prediction to the
contract source, the function, the finalized global model and the
prediction-specific evidence. VERIFIED records only that the FL round
reached validator quorum (verification_basis); nobody checks the
prediction itself.

Provenance (model-binding repair, 2026-11-13). A store constructed with
finalization_source=<chain> checks each entry against that backend's
finalization record before VERIFIED: exactly one record for the entry's
round, finalized, with a 64-hex accepted digest equal to the entry's
model_hash; quorum_count is copied from the record's num_ok and a different
caller-supplied count is refused. Such entries get provenance_status
"provenance_verified". report_vuln on such a store also requires the
prediction record and checks it field by field against the entry.

  * malformed input (empty or non-hex hashes, record/entry disagreement,
    record hash mismatch) raises MalformedLifecycleRecord and stores nothing;
  * a well-formed entry the backend contradicts (unfinalized or unknown
    round, different accepted digest) raises ProvenanceRejected; the entry
    stays REPORTED with provenance_status "provenance_rejected";
  * a store without a finalization source keeps the old behaviour
    (caller-supplied quorum) and marks entries "provenance_unverified".

Entries loaded from older JSON have provenance_status "not_recorded". The
finalization source is read in-process and is not authenticated: for the
mock it is a local JSON ledger, for PureChainAdapter its local mirror.

Prediction schema (v3 guard repair). A store constructed with
prediction_schema=<PredictionSchema> (the FL loop passes V3_PREDICTION_SCHEMA
in v3 mode) also checks, before storing anything, that the entry class and
the record class are the same int (bool refused) in 0..num_classes-1, that
probs holds exactly num_classes finite int/float values (bool refused) in
[0, 1] summing to 1 within PROB_SUM_ATOL, that pred_class indexes a maximal
probability, and that the record declares the schema's evidence_status.
Failures raise MalformedLifecycleRecord; nothing is normalised, clamped or
relabelled. The schema comes from the constructor, never from the record.
Passing it checks the record's form only: it does not show that a model
produced the record, that the model was installed, or that the predicted
class is correct for the contract. Class 0 is a valid class; which classes
the loop reports is decided by its reporting gate (fl_loop._lifecycle_reportable).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from .hashing import hash_bytes, hash_metadata


class LifecycleState:
    REPORTED = "REPORTED"
    VERIFIED = "VERIFIED"
    PATCHED  = "PATCHED"
    CLOSED   = "CLOSED"


@dataclass
class VulnEntry:
    entry_id:      str
    contract_hash: str
    vuln_class:    int
    evidence_hash: str
    round:         int
    confidence:    float
    state:         str   = LifecycleState.REPORTED
    patched_hash:  str   = ""
    audit_hash:    str   = ""
    reported_at:   float = field(default_factory=time.time)
    verified_at:   float = 0.0
    patched_at:    float = 0.0
    closed_at:     float = 0.0
    quorum_count:  int   = 0
    # Binding fields; empty in entries written before Phase 1.
    function_id:              str = ""
    model_hash:               str = ""
    contract_version_hash:    str = ""
    prediction_evidence_hash: str = ""
    verification_basis:       str = "aggregation_round_quorum"
    backend:                  str = "mock_json_offchain"
    # Model-binding repair; "not_recorded" in entries written before it.
    provenance_status:        str = "not_recorded"
    provenance_detail:        str = ""


PROVENANCE_VERIFIED = "provenance_verified"
PROVENANCE_REJECTED = "provenance_rejected"
PROVENANCE_UNVERIFIED = "provenance_unverified"
BASIS_FINALIZATION_RECORD = "finalization_record_quorum_unauthenticated_backend"
BASIS_CALLER_QUORUM = "caller_supplied_quorum_unverified"


class MalformedLifecycleRecord(ValueError):
    """The submitted entry or prediction record is not well-formed or self-consistent."""


class ProvenanceRejected(ValueError):
    """A well-formed entry that the backend finalization record does not support."""


# Records store probs rounded to 6 decimals (prediction_evidence_record), so
# each of the 4 entries moves by at most 5e-7 (sum by at most 2e-6); a float32
# softmax over 4 classes sums to 1 within a few float32 ulps (~1e-7 each).
# 1e-5 covers both with margin and is far below any meaningful mass.
PROB_SUM_ATOL = 1e-5
# Tie rule: pred_class must index an entry equal to max(probs). Rounding to 6
# decimals is monotone, so the full-precision argmax always indexes a maximal
# rounded entry; rounding can merge distinct values into a tie, and the record
# cannot reveal the full-precision order, so any maximal index is accepted.
TIE_RULE = "pred_class indexes a maximal entry of the recorded probs; any tied maximal index accepted"


@dataclass(frozen=True)
class PredictionSchema:
    num_classes: int
    required_evidence_status: str | None
    prob_sum_atol: float = PROB_SUM_ATOL
    tie_rule: str = TIE_RULE


def _v3_schema() -> PredictionSchema:
    from .model_dispatch import EVIDENCE_UNAVAILABLE_V3
    return PredictionSchema(num_classes=4, required_evidence_status=EVIDENCE_UNAVAILABLE_V3)


def _is_class(v: Any, n: int) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v < n


def prediction_schema_problems(schema: PredictionSchema, vuln_class: Any,
                               record: dict[str, Any]) -> list[str]:
    """Schema violations of an (entry class, prediction record) pair; [] if none."""
    bad: list[str] = []
    n = schema.num_classes
    if not _is_class(vuln_class, n):
        bad.append(f"entry vuln_class must be an int in 0..{n - 1}, got {vuln_class!r}")
    pc = record.get("pred_class")
    if not _is_class(pc, n):
        bad.append(f"record pred_class must be an int in 0..{n - 1}, got {pc!r}")
    elif type(pc) is not type(vuln_class) or pc != vuln_class:
        bad.append(f"record pred_class {pc!r} differs from entry vuln_class {vuln_class!r}")
    probs = record.get("probs")
    if not isinstance(probs, list) or len(probs) != n:
        bad.append(f"record probs must be a list of exactly {n} numbers, got "
                   f"{type(probs).__name__} of length "
                   f"{len(probs) if isinstance(probs, (list, tuple)) else 'n/a'}")
    else:
        numeric = all(isinstance(p, (int, float)) and not isinstance(p, bool) for p in probs)
        if not numeric:
            bad.append("record probs contains a non-numeric or bool value")
        elif not all(math.isfinite(p) for p in probs):
            bad.append("record probs contains NaN or infinity")
        elif not all(0.0 <= p <= 1.0 for p in probs):
            bad.append("record probs contains a value outside [0, 1]")
        else:
            total = math.fsum(probs)
            if abs(total - 1.0) > schema.prob_sum_atol:
                bad.append(f"record probs sum to {total!r}, not 1 within {schema.prob_sum_atol}")
            if _is_class(pc, n) and probs[pc] != max(probs):
                bad.append(f"record pred_class {pc} does not index a maximal probability "
                           f"({schema.tie_rule})")
    if schema.required_evidence_status is not None:
        if record.get("evidence_status", None) != schema.required_evidence_status \
                or not isinstance(record.get("evidence_status"), str):
            bad.append(f"record evidence_status must be {schema.required_evidence_status!r}, "
                       f"got {record.get('evidence_status', '<absent>')!r}")
    return bad


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _outcomes_for(source: Any, round_: int) -> list[Any]:
    if hasattr(source, "get_outcomes"):
        return list(source.get_outcomes(round_))
    return [o for o in source.ledger.outcomes if o.round == round_]


_PREV_STATE = {
    LifecycleState.VERIFIED: LifecycleState.REPORTED,
    LifecycleState.PATCHED: LifecycleState.VERIFIED,
    LifecycleState.CLOSED: LifecycleState.PATCHED,
}


class MockLifecycleChain:
    """JSON-backed mock for VulnLifecycle contract.

    Legacy entry ids are SHA-256(contract_hash_bytes || round_bytes), which
    matches the Solidity contract's keccak256(abi.encodePacked(contractHash, round))
    in structure (though not hash function). Two predictions on the same
    contract hash in the same round collide, and report_vuln used to overwrite
    silently. Entries with a function_id or model_hash also bind those.

    Transitions follow the contract's require(state == ...) checks; unlike
    the contract, unknown ids and duplicate reports are rejected.
    """

    def __init__(self, path: str, finalization_source: Any = None,
                 prediction_schema: PredictionSchema | None = None):
        if prediction_schema is not None and not isinstance(prediction_schema, PredictionSchema):
            raise TypeError(f"prediction_schema must be a PredictionSchema, got "
                            f"{type(prediction_schema).__name__}")
        self.path = path
        self.finalization_source = finalization_source
        self.prediction_schema = prediction_schema
        self.entries: dict[str, VulnEntry] = {}
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if os.path.exists(path) and os.path.getsize(path) > 2:
            with open(path) as f:
                raw = json.load(f)
            self.entries = {k: VulnEntry(**v) for k, v in raw.items()}
        else:
            self._flush()

    # ---- deterministic id ------------------------------------------------

    @staticmethod
    def _make_id(
        contract_hash: str, round_: int, function_id: str = "", model_hash: str = ""
    ) -> str:
        raw = bytes.fromhex(contract_hash) + round_.to_bytes(32, "big")
        if function_id or model_hash:
            fid = function_id.encode("utf-8")
            raw += len(fid).to_bytes(4, "big") + fid + bytes.fromhex(model_hash)
        return hashlib.sha256(raw).hexdigest()

    # ---- public API ------------------------------------------------------

    def report_vuln(
        self,
        contract_hash: str,
        vuln_class: int,
        evidence_hash: str,
        round_: int,
        confidence: float,
        function_id: str = "",
        model_hash: str = "",
        contract_version_hash: str = "",
        prediction_evidence_hash: str = "",
        prediction_record: dict[str, Any] | None = None,
    ) -> str:
        if (self.finalization_source is not None or prediction_record is not None
                or self.prediction_schema is not None):
            self._check_well_formed(contract_hash, vuln_class, round_, function_id, model_hash,
                                    contract_version_hash, prediction_evidence_hash,
                                    prediction_record, evidence_hash, self.prediction_schema)
        entry_id = self._make_id(contract_hash, round_, function_id, model_hash)
        if entry_id in self.entries:
            raise ValueError(f"duplicate lifecycle entry {entry_id[:12]}")
        self.entries[entry_id] = VulnEntry(
            entry_id=entry_id,
            contract_hash=contract_hash,
            vuln_class=vuln_class,
            evidence_hash=evidence_hash,
            round=round_,
            confidence=confidence,
            function_id=function_id,
            model_hash=model_hash,
            contract_version_hash=contract_version_hash,
            prediction_evidence_hash=prediction_evidence_hash,
        )
        self._flush()
        return entry_id

    @staticmethod
    def _check_well_formed(contract_hash, vuln_class, round_, function_id, model_hash,
                           contract_version_hash, prediction_evidence_hash,
                           record, evidence_hash: str | None = None,
                           schema: PredictionSchema | None = None) -> None:
        bad = []
        for name, v in (("contract_hash", contract_hash), ("model_hash", model_hash),
                        ("prediction_evidence_hash", prediction_evidence_hash)):
            if not _is_hex64(v):
                bad.append(f"{name} must be 64 lowercase hex chars, got {v!r:.20}")
        if contract_version_hash and not _is_hex64(contract_version_hash):
            bad.append("contract_version_hash is not 64 hex chars")
        if not function_id:
            bad.append("function_id is empty")
        if not isinstance(round_, int) or isinstance(round_, bool) or round_ < 1:
            bad.append(f"round must be a positive int, got {round_!r}")
        if record is None:
            bad.append("prediction record is required")
        else:
            expect = {"function_id": function_id, "round": round_, "model_hash": model_hash,
                      "pred_class": vuln_class}
            for k, v in expect.items():
                if record.get(k) != v:
                    bad.append(f"prediction record {k}={record.get(k)!r} but entry has {v!r}")
            ident = record.get("model_identity")
            if ident is not None:
                if ident.get("state_digest") != model_hash:
                    bad.append("prediction record model_identity.state_digest differs from model_hash")
                if ident.get("accepted_round") != round_:
                    bad.append(f"prediction record model_identity.accepted_round="
                               f"{ident.get('accepted_round')!r} but entry round is {round_!r}")
            if "evidence_status" in record:
                # A model without node evidence: the absence must be stated
                # consistently in the record and the entry.
                if record.get("evidence") is not None:
                    bad.append("prediction record declares evidence unavailable but carries evidence")
                if evidence_hash:
                    bad.append("entry evidence_hash is set although the prediction record "
                               "declares evidence unavailable")
            src = record.get("contract_source_sha256")
            if src is not None and src != contract_hash:
                bad.append("prediction record contract_source_sha256 differs from contract_hash")
            if prediction_evidence_hash and hash_prediction_evidence(record) != prediction_evidence_hash:
                bad.append("prediction_evidence_hash is not the hash of the prediction record")
            if schema is not None:
                bad.extend(prediction_schema_problems(schema, vuln_class, record))
        if bad:
            raise MalformedLifecycleRecord("; ".join(bad))

    def verify_vuln(self, entry_id: str, quorum_count: int | None = None) -> None:
        """REPORTED -> VERIFIED.

        With a finalization source, the entry is checked against the backend
        record and quorum_count is taken from it; passing a different count
        raises MalformedLifecycleRecord. Without one, the caller's count is
        stored and the entry is marked provenance_unverified.
        """
        if entry_id not in self.entries:
            raise KeyError(f"unknown lifecycle entry {entry_id[:12]}")
        e = self.entries[entry_id]
        if self.finalization_source is None:
            if quorum_count is None:
                raise ValueError("quorum_count is required without a finalization source")
            e = self._transition(entry_id, LifecycleState.VERIFIED)
            e.quorum_count = quorum_count
            e.verification_basis = BASIS_CALLER_QUORUM
            e.provenance_status = PROVENANCE_UNVERIFIED
            e.verified_at = time.time()
            self._flush()
            return
        if e.state != _PREV_STATE[LifecycleState.VERIFIED]:
            self._transition(entry_id, LifecycleState.VERIFIED)   # raises
        if not (_is_hex64(e.model_hash) and _is_hex64(e.contract_hash)
                and _is_hex64(e.prediction_evidence_hash) and e.function_id):
            raise MalformedLifecycleRecord(
                f"entry {entry_id[:12]} lacks model/contract/prediction-evidence binding")
        outcomes = _outcomes_for(self.finalization_source, e.round)
        reason = None
        if not outcomes:
            reason = f"no finalization record for round {e.round}"
        elif len(outcomes) > 1:
            reason = f"{len(outcomes)} finalization records for round {e.round}"
        else:
            o = outcomes[0]
            if not o.finalized:
                reason = f"round {e.round} is not finalized"
            elif not _is_hex64(o.accepted_global_hash):
                reason = f"round {e.round} finalization record has no accepted digest"
            elif o.accepted_global_hash != e.model_hash:
                reason = (f"entry model_hash {e.model_hash[:12]} is not round {e.round}'s "
                          f"accepted digest {o.accepted_global_hash[:12]}")
            elif quorum_count is not None and quorum_count != o.num_ok:
                raise MalformedLifecycleRecord(
                    f"caller quorum_count {quorum_count} differs from finalization "
                    f"record num_ok {o.num_ok}")
        if reason is not None:
            e.provenance_status = PROVENANCE_REJECTED
            e.provenance_detail = reason
            self._flush()
            raise ProvenanceRejected(reason)
        o = outcomes[0]
        e = self._transition(entry_id, LifecycleState.VERIFIED)
        e.quorum_count = int(o.num_ok)
        e.verification_basis = BASIS_FINALIZATION_RECORD
        e.provenance_status = PROVENANCE_VERIFIED
        e.provenance_detail = f"round {o.round} accepted {o.accepted_global_hash}"
        e.verified_at = time.time()
        self._flush()

    def patch_vuln(self, entry_id: str, new_contract_hash: str) -> None:
        e = self._transition(entry_id, LifecycleState.PATCHED)
        e.patched_hash = new_contract_hash
        e.patched_at = time.time()
        self._flush()

    def close_vuln(self, entry_id: str, audit_hash: str) -> None:
        e = self._transition(entry_id, LifecycleState.CLOSED)
        e.audit_hash = audit_hash
        e.closed_at = time.time()
        self._flush()

    def _transition(self, entry_id: str, new_state: str) -> VulnEntry:
        if entry_id not in self.entries:
            raise KeyError(f"unknown lifecycle entry {entry_id[:12]}")
        e = self.entries[entry_id]
        if e.state != _PREV_STATE[new_state]:
            raise ValueError(
                f"entry {entry_id[:12]} is {e.state}; {new_state} requires "
                f"{_PREV_STATE[new_state]}"
            )
        e.state = new_state
        return e

    def get_entries_by_round(self, round_: int) -> list[VulnEntry]:
        return [e for e in self.entries.values() if e.round == round_]

    def summary(self) -> dict[str, int]:
        states = [e.state for e in self.entries.values()]
        return {s: states.count(s) for s in set(states)}

    # ---- persistence -----------------------------------------------------

    def _flush(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(
                {k: asdict(v) for k, v in self.entries.items()}, f, indent=2
            )
        os.replace(tmp, self.path)


# ---- binding helpers -------------------------------------------------------

def prediction_evidence_record(
    function_id: str,
    round_: int,
    model_hash: str,
    pred_class: int,
    probs: list[float],
    evidence: dict | None,
    model_identity: dict[str, Any] | None = None,
    evidence_status: str | None = None,
) -> dict[str, Any]:
    """The per-prediction record whose hash a lifecycle entry commits to.

    `round` is the accepted round of the model that produced the prediction.
    `model_identity` (ActiveModelIdentity.as_dict()) is added when given, so
    records written without it hash exactly as before. `evidence_status` is
    added only for models without node evidence (evidence must then be None).
    """
    record = {
        "function_id": function_id,
        "round": round_,
        "model_hash": model_hash,
        "pred_class": pred_class,
        "probs": [round(float(p), 6) for p in probs],
        "evidence": evidence,
    }
    if model_identity is not None:
        record["model_identity"] = dict(model_identity)
    if evidence_status is not None:
        if evidence is not None:
            raise ValueError("evidence_status is only for predictions without evidence")
        record["evidence_status"] = evidence_status
    return record


def hash_prediction_evidence(record: dict[str, Any]) -> str:
    return hash_metadata(record)


def resolve_contract_source(
    contract_stem: str,
    source_root: str = "data/smartbugs_curated/dataset",
    solidifi_root: str = "data/solidifi_repo/buggy_contracts",
) -> Path | None:
    """Map a manifest contract_stem to the local .sol file it was parsed from.

    SmartBugs stems are "<category>_<name>" (categories contain underscores,
    so every split point is tried); SolidiFI stems are
    "solidifi_<category>_buggy_<n>" with the directory name lower-cased and
    "-" replaced by "_". Returns None when no file matches. The local file
    is not guaranteed to be byte-identical to what was parsed historically.
    """
    if contract_stem.startswith("solidifi_"):
        rest = contract_stem[len("solidifi_"):]
        category, sep, name = rest.rpartition("_buggy_")
        root = Path(solidifi_root)
        if sep and root.is_dir():
            for d in root.iterdir():
                if d.is_dir() and d.name.lower().replace("-", "_") == category:
                    candidate = d / f"buggy_{name}.sol"
                    if candidate.is_file():
                        return candidate
        return None
    root = Path(source_root)
    parts = contract_stem.split("_")
    for i in range(1, len(parts)):
        candidate = root / "_".join(parts[:i]) / ("_".join(parts[i:]) + ".sol")
        if candidate.is_file():
            return candidate
    return None


def contract_source_hash(
    contract_stem: str, original_label: int | None = None, **roots: str
) -> str:
    """SHA-256 of the contract's local source bytes, or "" if not found.

    With original_label, SolidiFI stems resolve to the file the graph builder
    actually parsed (splits.resolve_source). For the TOD, Unchecked-Send,
    Unhandled-Exceptions and tx.origin stems that is the Overflow-Underflow
    file, not the file the stem names.
    """
    if original_label is not None and contract_stem.startswith("solidifi_"):
        from .splits import resolve_source
        path = resolve_source(contract_stem, original_label)["source_path"]
    else:
        path = resolve_contract_source(contract_stem, **roots)
    return hash_bytes(path.read_bytes()) if path is not None else ""


V3_PREDICTION_SCHEMA = _v3_schema()
