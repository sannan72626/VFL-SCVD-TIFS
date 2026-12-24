"""Run and checkpoint provenance (Phase 2A).

source_snapshot() records the git HEAD, a hash of the uncommitted diff and the
SHA-256 of every tracked and untracked source file, so a result can be traced
to the code that produced it even when the working tree is dirty.

Checkpoints written by save_checkpoint() carry a sidecar
<checkpoint>.provenance.json naming the checkpoint's SHA-256, the split
manifests it was trained against, the hash and list of the graph IDs it was
trained on, and the split it was selected on. verify_warm_start() accepts a
warm-start checkpoint only if its sidecar matches the current split and its
training IDs are a subset of the IDs permitted for training. Historical
checkpoints have no sidecar and are rejected.
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import torch

ROOT = Path(__file__).parent.parent
SIDECAR_SUFFIX = ".provenance.json"
# Code and configs only. Run outputs (phase2a/runs) must stay out, or each
# run's snapshot would hash the previous runs' results; ":(glob)" stops
# data/*.py from matching the vendored data/smartbugs_repo tree.
SOURCE_PATHSPECS = ("src", "scripts", "tests", ":(glob)data/*.py", "phase2a/configs",
                    "requirements.txt")


class CheckpointProvenanceError(ValueError):
    """Raised when a warm-start checkpoint cannot be verified for this run."""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_sha256(graph_ids: Iterable[str]) -> str:
    """Order-independent hash of a set of graph IDs."""
    return hashlib.sha256("\n".join(sorted(graph_ids)).encode()).hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return ""


def source_snapshot() -> dict[str, Any]:
    """HEAD, dirty status, diff hash and per-file hashes of the source tree."""
    head = _git("rev-parse", "HEAD").strip()
    status = _git("status", "--porcelain")
    diff = _git("diff", "HEAD", "--", *SOURCE_PATHSPECS)
    listed = _git("ls-files", "--cached", "--others", "--exclude-standard",
                  "--", *SOURCE_PATHSPECS)
    files = {}
    for rel in sorted(set(listed.splitlines())):
        p = ROOT / rel
        if p.is_file() and "__pycache__" not in rel:
            files[rel] = sha256_file(p)
    snapshot_sha = hashlib.sha256(
        json.dumps({"head": head, "files": files}, sort_keys=True).encode()
    ).hexdigest()
    return {
        "git_head": head,
        "dirty": bool(status.strip()),
        "status_porcelain": status.splitlines(),
        "source_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "files": files,
        "snapshot_sha256": snapshot_sha,
    }


def environment_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    for name in ("torch_geometric", "sklearn", "numpy", "scipy", "yaml", "networkx"):
        try:
            versions[name] = __import__(name).__version__
        except ImportError:
            versions[name] = None
    return versions


def redact_config(cfg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    if "private_key" in out.get("blockchain", {}):
        out["blockchain"]["private_key"] = ""
    return out


def sidecar_path(ckpt_path: str | Path) -> Path:
    return Path(str(ckpt_path) + SIDECAR_SUFFIX)


def save_checkpoint(
    state: dict[str, torch.Tensor],
    path: str | Path,
    run_record: dict[str, Any],
    training_graph_ids: list[str],
    selected_on: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save a state dict and its provenance sidecar; return the sidecar."""
    torch.save(state, path)
    sidecar = {
        "checkpoint": str(path),
        "checkpoint_sha256": sha256_file(path),
        "split": run_record["split"],
        "training_graph_ids_sha256": ids_sha256(training_graph_ids),
        "training_graph_ids": sorted(training_graph_ids),
        "selected_on": selected_on,
        "source_snapshot_sha256": run_record["source"]["snapshot_sha256"],
        "seed": run_record["seed"],
        "partition_seed": run_record.get("partition_seed"),
        "init_checkpoint": run_record.get("init_checkpoint"),
        **(extra or {}),
    }
    with open(sidecar_path(path), "w") as f:
        json.dump(sidecar, f, indent=1)
    return sidecar


def verify_warm_start(
    ckpt_path: str | Path,
    split_record: dict[str, Any],
    permitted_training_ids: set[str],
) -> dict[str, Any]:
    """Return the sidecar of a checkpoint that is valid for this run, else raise."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise CheckpointProvenanceError(f"{ckpt_path}: checkpoint not found")
    side = sidecar_path(ckpt_path)
    if not side.is_file():
        raise CheckpointProvenanceError(
            f"{ckpt_path}: no provenance sidecar ({side.name}); its training data and "
            "selection split cannot be verified, so it cannot initialise a confirmatory run"
        )
    with open(side) as f:
        meta = json.load(f)
    actual = sha256_file(ckpt_path)
    if meta.get("checkpoint_sha256") != actual:
        raise CheckpointProvenanceError(
            f"{ckpt_path}: sha256 {actual[:12]} does not match sidecar "
            f"{str(meta.get('checkpoint_sha256'))[:12]}"
        )
    want = split_record.get("manifests", {})
    have = meta.get("split", {}).get("manifests", {})
    for name in ("train", "val", "test"):
        if have.get(name) != want.get(name):
            raise CheckpointProvenanceError(
                f"{ckpt_path}: trained against a different {name} manifest "
                f"({str(have.get(name))[:12]} vs {str(want.get(name))[:12]})"
            )
    ids = meta.get("training_graph_ids")
    if ids is None or ids_sha256(ids) != meta.get("training_graph_ids_sha256"):
        raise CheckpointProvenanceError(f"{ckpt_path}: training ID list missing or inconsistent")
    foreign = set(ids) - permitted_training_ids
    if foreign:
        raise CheckpointProvenanceError(
            f"{ckpt_path}: trained on {len(foreign)} graphs outside the permitted training set"
        )
    if meta.get("selected_on") == "test":
        raise CheckpointProvenanceError(f"{ckpt_path}: selected on test data")
    return meta
