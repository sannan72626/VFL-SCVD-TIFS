"""Accepted-model installation and prediction binding for the FL loop.

The validator committee and MockPureChain agree on a *production digest*,
hash_state_dict(): every tensor cast to float32, names and bytes only. That
digest does not encode dtype or shape and maps several distinct states to
one value (an int64 buffer and its float32 cast hash the same). This module
therefore checks installation with an exact comparison as well:

  * keys, shapes, dtypes and raw tensor bytes of the state actually loaded
    into a fresh model must equal those of the intended (candidate) state,
    with no conversion before comparison;
  * hash_state_dict() of the loaded state must equal the finalization
    record's accepted_global_hash.

A candidate that fails either check is not installed; the caller keeps the
previous model and its identity. Nothing here changes how states are
aggregated: a candidate whose dtypes the model cannot hold (BatchNorm's int64
num_batches_tracked after float32 FedAvg) is rejected, not repaired.

bound_inference() checks the installed model's state before and after a
block of inference, so predictions can be tied to the state that produced
them. All checks run in-process; none authenticates the backend that
produced the finalization record.
"""

from __future__ import annotations

import hashlib
import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import torch
import torch.nn as nn

from .hashing import hash_state_dict

_HEX64 = re.compile(r"[0-9a-f]{64}")

ORIGIN_INIT_RANDOM = "init_random"
ORIGIN_INIT_CHECKPOINT = "init_checkpoint"
ORIGIN_ACCEPTED_ROUND = "accepted_round"

INSTALLED = "installed"
FAILED = "installation_failed"
NOT_FINALIZED = "not_finalized_retained"


class ModelBindingError(RuntimeError):
    """The model's state changed, or does not match the identity it claims."""


def is_hex64(value: Any) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def snapshot_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Detached CPU clones; the dtype and bytes are left untouched."""
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def _raw_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous().reshape(-1)
    return t.view(torch.uint8).numpy().tobytes()


def raw_state_digest(state: dict[str, torch.Tensor]) -> str:
    """SHA-256 over sorted (name, dtype, shape, raw bytes). No dtype cast."""
    h = hashlib.sha256()
    for name in sorted(state):
        t = state[name]
        h.update(name.encode() + b"\0")
        h.update(str(t.dtype).encode() + b"\0")
        h.update(repr(tuple(t.shape)).encode() + b"\0")
        b = _raw_bytes(t)
        h.update(len(b).to_bytes(8, "big") + b)
    return h.hexdigest()


def compare_states_exact(
    intended: dict[str, torch.Tensor], loaded: dict[str, torch.Tensor]
) -> list[str]:
    """Differences in keys, shapes, dtypes or raw bytes; empty when identical."""
    problems: list[str] = []
    missing = sorted(set(intended) - set(loaded))
    extra = sorted(set(loaded) - set(intended))
    if missing:
        problems.append(f"missing keys after load: {missing[:5]}")
    if extra:
        problems.append(f"unexpected keys after load: {extra[:5]}")
    for name in sorted(set(intended) & set(loaded)):
        a, b = intended[name], loaded[name]
        if a.dtype != b.dtype:
            problems.append(f"{name}: dtype {a.dtype} -> {b.dtype}")
            continue
        if tuple(a.shape) != tuple(b.shape):
            problems.append(f"{name}: shape {tuple(a.shape)} -> {tuple(b.shape)}")
            continue
        if _raw_bytes(a) != _raw_bytes(b):
            problems.append(f"{name}: tensor bytes differ")
    return problems


@dataclass(frozen=True)
class ActiveModelIdentity:
    """Which state is installed and where it came from.

    accepted_round is None until a round's candidate has been finalized and
    installed; before that the origin is the random initialisation or an
    init checkpoint (whose file hash is recorded separately from the state).
    """

    state_digest: str            # hash_state_dict (production digest)
    raw_state_sha256: str        # raw_state_digest (dtype/shape/bytes)
    origin: str
    accepted_round: int | None = None
    init_checkpoint_sha256: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "state_digest": self.state_digest,
            "raw_state_sha256": self.raw_state_sha256,
            "origin": self.origin,
            "accepted_round": self.accepted_round,
            "init_checkpoint_sha256": self.init_checkpoint_sha256,
        }


def initial_identity(
    state: dict[str, torch.Tensor], init_checkpoint_sha256: str | None = None
) -> ActiveModelIdentity:
    return ActiveModelIdentity(
        state_digest=hash_state_dict(state),
        raw_state_sha256=raw_state_digest(state),
        origin=ORIGIN_INIT_CHECKPOINT if init_checkpoint_sha256 else ORIGIN_INIT_RANDOM,
        accepted_round=None,
        init_checkpoint_sha256=init_checkpoint_sha256,
    )


@dataclass
class InstallResult:
    status: str
    attempted_round: int
    candidate_digest: str
    accepted_digest: str | None
    identity: ActiveModelIdentity      # new identity if installed, else the retained one
    reasons: list[str] = field(default_factory=list)
    model: nn.Module | None = None     # fresh instance holding the state, if installed
    state: dict[str, torch.Tensor] | None = None

    @property
    def installed(self) -> bool:
        return self.status == INSTALLED


def load_exact(
    model_factory: Callable[[], nn.Module], state: dict[str, torch.Tensor]
) -> tuple[nn.Module, dict[str, torch.Tensor]]:
    """Load into a fresh model; raise ModelBindingError unless the loaded state
    equals `state` exactly (keys, shapes, dtypes, bytes)."""
    model = model_factory()
    try:
        model.load_state_dict(state, strict=True)
    except (RuntimeError, KeyError, TypeError) as exc:
        raise ModelBindingError(f"load_state_dict failed: {exc}") from exc
    loaded = snapshot_state(model.state_dict())
    problems = compare_states_exact(state, loaded)
    if problems:
        raise ModelBindingError("; ".join(problems[:5]))
    return model, loaded


def install_candidate(
    model_factory: Callable[[], nn.Module],
    candidate_state: dict[str, torch.Tensor],
    outcome: Any,
    current: ActiveModelIdentity,
    attempted_round: int,
) -> InstallResult:
    """Install `candidate_state` only if it is what the finalization record accepted.

    `outcome` is the backend's RoundOutcome for `attempted_round`. The accepted
    digest comes from outcome.accepted_global_hash; a finalized digest is never
    rewritten here. On any failure the result carries `current` unchanged.
    """
    candidate_digest = hash_state_dict(candidate_state)
    accepted = getattr(outcome, "accepted_global_hash", None)

    def _fail(status: str, *reasons: str) -> InstallResult:
        return InstallResult(status, attempted_round, candidate_digest, accepted,
                             current, list(reasons))

    if not getattr(outcome, "finalized", False):
        return _fail(NOT_FINALIZED, "round not finalized")
    if getattr(outcome, "round", attempted_round) != attempted_round:
        return _fail(FAILED, f"finalization record is for round {outcome.round}, "
                             f"not {attempted_round}")
    if not is_hex64(accepted):
        return _fail(FAILED, f"finalization record has no valid accepted digest ({accepted!r})")
    if candidate_digest != accepted:
        return _fail(FAILED, "candidate digest differs from accepted digest")
    try:
        model, loaded = load_exact(model_factory, candidate_state)
    except ModelBindingError as exc:
        return _fail(FAILED, f"loaded state differs from candidate: {exc}")
    loaded_digest = hash_state_dict(loaded)
    if loaded_digest != accepted:
        return _fail(FAILED, "loaded-state digest differs from accepted digest")
    identity = ActiveModelIdentity(
        state_digest=loaded_digest,
        raw_state_sha256=raw_state_digest(loaded),
        origin=ORIGIN_ACCEPTED_ROUND,
        accepted_round=attempted_round,
    )
    return InstallResult(INSTALLED, attempted_round, candidate_digest, accepted,
                         identity, [], model, loaded)


def check_model_identity(model: nn.Module, identity: ActiveModelIdentity) -> None:
    state = model.state_dict()
    raw = raw_state_digest(state)
    if raw != identity.raw_state_sha256:
        raise ModelBindingError(
            f"model state {raw[:12]} is not the identified state "
            f"{identity.raw_state_sha256[:12]} (accepted_round={identity.accepted_round})")
    if hash_state_dict(state) != identity.state_digest:
        raise ModelBindingError("model production digest differs from identity")


_INFERENCE_LOCK = threading.Lock()


@contextmanager
def bound_inference(model: nn.Module, identity: ActiveModelIdentity) -> Iterator[None]:
    """Critical section for inference whose outputs will cite `identity`.

    Checks the state before entry and again on exit (raising ModelBindingError
    on exit if it changed). Callers must hold back any record built inside the
    block until the block has exited without error. The lock only serialises
    callers in this process; it is not a security boundary.
    """
    with _INFERENCE_LOCK:
        check_model_identity(model, identity)
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                yield
        finally:
            model.train(was_training)
        check_model_identity(model, identity)
