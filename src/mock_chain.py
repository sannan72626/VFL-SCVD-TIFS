"""JSON-backed mock PureChain ledger.

Three registries match the on-chain contracts described in the paper:

- UpdateRegistry     — per-client update hashes per round
- ModelRegistry      — global model hash + aggregation metadata per round
- VerificationLog    — per-validator verdicts per round

The ledger is flushed to disk after every transaction so a second terminal
running `tail -f` or `cat` can observe state in real time. This stands in
for the real PureChain RPC layer; the public interface (submit_update,
submit_global, submit_verdict, finalize_round) is what a `web3.py`-backed
adapter would expose.

PoA² is reflected here as: a fixed validator set submits verdicts, and a
2f+1 quorum out of 3f+1 finalizes a round. With 4 validators and quorum 3
the system tolerates one Byzantine validator.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class UpdateEntry:
    round: int
    client_id: str
    update_hash: str
    timestamp: float


@dataclass
class GlobalEntry:
    round: int
    global_model_hash: str
    aggregation_rule: str
    weights: dict[str, float]
    client_update_hashes: dict[str, str]
    timestamp: float
    evidence_hash: str = ""


@dataclass
class VerdictEntry:
    round: int
    validator_id: str
    verdict: str  # "OK" | "REJECT"
    recomputed_hash: str
    reported_hash: str
    timestamp: float


@dataclass
class RoundOutcome:
    round: int
    finalized: bool
    accepted_global_hash: str | None
    num_ok: int
    num_reject: int
    timestamp: float


@dataclass
class Ledger:
    updates: list[UpdateEntry] = field(default_factory=list)
    globals_: list[GlobalEntry] = field(default_factory=list)
    verdicts: list[VerdictEntry] = field(default_factory=list)
    outcomes: list[RoundOutcome] = field(default_factory=list)


class MockPureChain:
    """In-process mock of a PureChain PoA² consortium ledger."""

    def __init__(self, ledger_path: str, num_validators: int, quorum: int):
        self.ledger_path = ledger_path
        self.num_validators = num_validators
        self.quorum = quorum
        self.ledger = Ledger()
        os.makedirs(os.path.dirname(ledger_path) or ".", exist_ok=True)
        self._flush()

    # ---- public API that a real PureChain client would also expose -------

    def submit_update(self, round_: int, client_id: str, update_hash: str) -> float:
        """Client commits its update hash. Returns simulated commit latency."""
        t0 = time.perf_counter()
        self.ledger.updates.append(
            UpdateEntry(round_, client_id, update_hash, time.time())
        )
        self._flush()
        return time.perf_counter() - t0

    def submit_global(
        self,
        round_: int,
        global_model_hash: str,
        aggregation_rule: str,
        weights: dict[str, float],
        client_update_hashes: dict[str, str],
        evidence_hash: str = "",
    ) -> float:
        t0 = time.perf_counter()
        self.ledger.globals_.append(
            GlobalEntry(
                round_,
                global_model_hash,
                aggregation_rule,
                weights,
                client_update_hashes,
                time.time(),
                evidence_hash,
            )
        )
        self._flush()
        return time.perf_counter() - t0

    def submit_verdict(
        self,
        round_: int,
        validator_id: str,
        verdict: str,
        recomputed_hash: str,
        reported_hash: str,
    ) -> float:
        t0 = time.perf_counter()
        self.ledger.verdicts.append(
            VerdictEntry(
                round_, validator_id, verdict, recomputed_hash, reported_hash, time.time()
            )
        )
        self._flush()
        return time.perf_counter() - t0

    def finalize_round(self, round_: int) -> RoundOutcome:
        """Tally the validator verdicts for `round_` and decide finality."""
        round_verdicts = [v for v in self.ledger.verdicts if v.round == round_]
        num_ok = sum(1 for v in round_verdicts if v.verdict == "OK")
        num_reject = sum(1 for v in round_verdicts if v.verdict == "REJECT")

        accepted_hash: str | None = None
        finalized = num_ok >= self.quorum
        if finalized:
            # Pick the OK verdicts' agreed hash. In a healthy system every
            # OK verdict carries the same recomputed_hash.
            ok_hashes = {v.recomputed_hash for v in round_verdicts if v.verdict == "OK"}
            if len(ok_hashes) == 1:
                accepted_hash = ok_hashes.pop()
            else:
                # Validators agreed on OK but disagreed on the actual hash —
                # treat as not finalized.
                finalized = False

        outcome = RoundOutcome(
            round=round_,
            finalized=finalized,
            accepted_global_hash=accepted_hash,
            num_ok=num_ok,
            num_reject=num_reject,
            timestamp=time.time(),
        )
        self.ledger.outcomes.append(outcome)
        self._flush()
        return outcome

    # ---- query helpers ----------------------------------------------------

    def get_global(self, round_: int) -> GlobalEntry | None:
        for g in self.ledger.globals_:
            if g.round == round_:
                return g
        return None

    def get_updates_for_round(self, round_: int) -> list[UpdateEntry]:
        return [u for u in self.ledger.updates if u.round == round_]

    def get_outcomes(self, round_: int) -> list[RoundOutcome]:
        """Every finalization record for `round_` (normally exactly one)."""
        return [o for o in self.ledger.outcomes if o.round == round_]

    # ---- persistence ------------------------------------------------------

    def _flush(self) -> None:
        payload: dict[str, Any] = {
            "updates": [asdict(u) for u in self.ledger.updates],
            "globals": [asdict(g) for g in self.ledger.globals_],
            "verdicts": [asdict(v) for v in self.ledger.verdicts],
            "outcomes": [asdict(o) for o in self.ledger.outcomes],
            "config": {
                "num_validators": self.num_validators,
                "quorum": self.quorum,
            },
        }
        # Atomic-ish write: write to .tmp then rename.
        tmp = self.ledger_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, self.ledger_path)
