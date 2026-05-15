"""Vulnerability lifecycle tracking for the FL-SCVD simulation.

MockLifecycleChain mirrors the VulnLifecycle.sol state machine in a
JSON-backed in-process store.  PureChainAdapter exposes the same API
backed by the on-chain contract.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field, asdict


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


class MockLifecycleChain:
    """JSON-backed mock for VulnLifecycle contract.

    Entry ids are deterministic: SHA-256(contract_hash_bytes || round_bytes).
    This matches the Solidity contract's keccak256(abi.encodePacked(contractHash, round))
    in structure (though not hash function), allowing reproducible ids across runs.
    """

    def __init__(self, path: str):
        self.path = path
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
    def _make_id(contract_hash: str, round_: int) -> str:
        raw = bytes.fromhex(contract_hash) + round_.to_bytes(32, "big")
        return hashlib.sha256(raw).hexdigest()

    # ---- public API ------------------------------------------------------

    def report_vuln(
        self,
        contract_hash: str,
        vuln_class: int,
        evidence_hash: str,
        round_: int,
        confidence: float,
    ) -> str:
        entry_id = self._make_id(contract_hash, round_)
        self.entries[entry_id] = VulnEntry(
            entry_id=entry_id,
            contract_hash=contract_hash,
            vuln_class=vuln_class,
            evidence_hash=evidence_hash,
            round=round_,
            confidence=confidence,
        )
        self._flush()
        return entry_id

    def verify_vuln(self, entry_id: str, quorum_count: int) -> None:
        e = self.entries[entry_id]
        e.state = LifecycleState.VERIFIED
        e.quorum_count = quorum_count
        e.verified_at = time.time()
        self._flush()

    def patch_vuln(self, entry_id: str, new_contract_hash: str) -> None:
        e = self.entries[entry_id]
        e.state = LifecycleState.PATCHED
        e.patched_hash = new_contract_hash
        e.patched_at = time.time()
        self._flush()

    def close_vuln(self, entry_id: str, audit_hash: str) -> None:
        e = self.entries[entry_id]
        e.state = LifecycleState.CLOSED
        e.audit_hash = audit_hash
        e.closed_at = time.time()
        self._flush()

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
