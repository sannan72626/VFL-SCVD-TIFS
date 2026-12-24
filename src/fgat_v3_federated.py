"""FunctionGATv3 (GroupNorm) on the fgat_v3 split in the verifiable FL loop.

Selected by model.architecture = "function_gat_v3" together with
dataset.loader = "function_graph_manifest_v3" (src/modes.py refuses either
without the other). Historical "function_gat" configurations are unchanged.

What this module provides:
  * build_function_gat_v3(): the factory. The architecture identity (and so
    representation, feature width, relation count and GroupNorm) is checked
    against src/graph_v3.py before a model is built.
  * check_federated_state_schema(): refuses a state FedAvg cannot hold
    exactly. FedAvg (src/aggregator.py) casts every tensor to float32, so
    only float32 tensors and no buffers are accepted. No integer-buffer
    policy is introduced.
  * split_record_v3(): verifies train and client_train against SHA256SUMS and
    their manifest_sha256; val, test and fltrust_root are not opened.
  * V3ManifestDataset: graphs decoded with src/dataset_v3.py. Each file is
    checked against graph_file_sha256 and model_input_sha256 at load time,
    and the cached graph is re-checked (exact bytes of x, edge_index,
    edge_type) on every access, so an in-memory change is refused.
  * group_components() / grouped_partition(): client assignment and smoke
    hold-out by whole groups (family_id joined with evidence unit).
  * SourceIndex: maps a function id to its .sol file and re-hashes the bytes.
  * load_run_checkpoint_v3(): accepts only checkpoints written by a v3 run
    with a matching sidecar and architecture identity.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from . import dataset_v3 as D
from . import graph_v3 as G
from .gat_model_v3 import ARCHITECTURE, ARCHITECTURE_VERSION, FunctionGATv3

ROOT = Path(__file__).resolve().parent.parent
SOURCES_FILE = ROOT / "data" / "function_graphs_v3" / "sources.json"
FEDERATED_NORMS = ("groupnorm",)


class V3IntegrationError(ValueError):
    """A configuration, state or checkpoint is incompatible with the v3 path."""


# ---------------------------------------------------------------- model -----

def build_function_gat_v3(cfg: dict) -> FunctionGATv3:
    m = cfg["model"]
    representation = m.get("representation", G.REPRESENTATION_VERSION)
    if representation != G.REPRESENTATION_VERSION:
        raise V3IntegrationError(f"model.representation {representation!r} is not "
                                 f"{G.REPRESENTATION_VERSION}")
    for key, want in (("node_feature_dim", G.FEATURE_DIM), ("num_relations", G.NUM_RELATIONS)):
        if m.get(key, want) != want:
            raise V3IntegrationError(f"model.{key}={m.get(key)} but {representation} has {want}")
    norm = m.get("norm", "groupnorm")
    if norm not in FEDERATED_NORMS:
        raise V3IntegrationError(
            f"model.norm={norm!r}: only {FEDERATED_NORMS} is supported in the federated loop "
            "(FedAvg returns float32 tensors; BatchNorm's int64 num_batches_tracked cannot be "
            "installed exactly)")
    model = FunctionGATv3(
        node_feature_dim=G.FEATURE_DIM, num_relations=G.NUM_RELATIONS,
        num_classes=cfg["dataset"]["num_classes"], hidden_dim=m.get("hidden_dim", 128),
        num_heads=m.get("num_heads", 4), dropout=m.get("dropout", 0.2),
        num_layers=m.get("num_layers", 4), norm=norm, norm_groups=m.get("norm_groups", 8),
        representation=representation)
    ident = model.identity()
    if ident["architecture"] != ARCHITECTURE or ident["architecture_version"] != ARCHITECTURE_VERSION:
        raise V3IntegrationError(f"unexpected architecture identity {ident}")
    return model


def check_federated_state_schema(model: nn.Module) -> dict[str, Any]:
    """Raise unless every state tensor is a float32 parameter; return the schema."""
    buffers = [n for n, _ in model.named_buffers()]
    state = model.state_dict()
    dtypes = Counter(str(t.dtype) for t in state.values())
    bad = sorted(n for n, t in state.items() if t.dtype != torch.float32)
    params = {n for n, _ in model.named_parameters()}
    non_param = sorted(set(state) - params)
    if buffers or bad or non_param:
        raise V3IntegrationError(
            f"state not representable by float32 FedAvg: buffers={buffers[:5]} "
            f"non_float32={bad[:5]} non_parameter_entries={non_param[:5]}")
    keys_blob = json.dumps([[k, list(t.shape)] for k, t in sorted(state.items())]).encode()
    return {"num_tensors": len(state), "num_parameters": int(sum(t.numel() for t in state.values())),
            "dtypes": dict(dtypes), "buffers": buffers,
            "state_schema_sha256": hashlib.sha256(keys_blob).hexdigest()}


# ---------------------------------------------------------------- split -----

def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256sums(split_dir: Path) -> dict[str, str]:
    out = {}
    for line in (split_dir / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            out[name.strip()] = digest
    return out


def read_manifest_v3(split_dir: str | Path, name: str) -> dict:
    """One fgat_v3 manifest, checked against SHA256SUMS, format and manifest_sha256."""
    split_dir = Path(split_dir)
    path = split_dir / f"{name}.json"
    raw = path.read_bytes()
    declared = _sha256sums(split_dir).get(path.name)
    if declared != _sha256_bytes(raw):
        raise D.DatasetIntegrityError(f"{path}: file sha256 does not match SHA256SUMS")
    doc = json.loads(raw)
    if doc.get("representation") != G.REPRESENTATION_VERSION:
        raise D.DatasetIntegrityError(f"{path}: representation {doc.get('representation')!r}")
    if doc.get("storage_format") != D.STORAGE_FORMAT:
        raise D.DatasetIntegrityError(f"{path}: storage format {doc.get('storage_format')!r}")
    if D.manifest_sha256(doc["entries"]) != doc.get("manifest_sha256"):
        raise D.DatasetIntegrityError(f"{path}: entries do not match manifest_sha256")
    return doc


def split_record_v3(split_dir: str | Path, read: tuple[str, ...] = ("train", "client_train")
                    ) -> dict[str, Any]:
    """Verified hashes of the manifests in `read`; the others are not opened."""
    split_dir = Path(split_dir)
    sums = _sha256sums(split_dir)
    manifests, files = {}, {}
    for name in read:
        doc = read_manifest_v3(split_dir, name)
        manifests[name] = doc["manifest_sha256"]
        files[name] = sums[f"{name}.json"]
    report_raw = (split_dir / "split_report.json").read_bytes()
    if sums.get("split_report.json") != _sha256_bytes(report_raw):
        raise D.DatasetIntegrityError("split_report.json does not match SHA256SUMS")
    readiness = json.loads(report_raw).get("readiness") or {}
    return {"split_dir": str(split_dir), "representation": G.REPRESENTATION_VERSION,
            "storage_format": D.STORAGE_FORMAT, "manifests": manifests,
            "manifest_files_sha256": files,
            "manifests_not_opened": {n: sums.get(f"{n}.json")
                                     for n in ("train", "client_train", "val", "test",
                                               "fltrust_root") if n not in read},
            "sha256sums_sha256": _sha256_bytes((split_dir / "SHA256SUMS").read_bytes()),
            "split_report_sha256": _sha256_bytes(report_raw),
            "confirmatory_eligible": readiness.get("confirmatory_eligible") is True,
            "readiness_blockers": readiness.get("blockers", ["split report declares no readiness"])}


# --------------------------------------------------------------- dataset ----

class V3ManifestDataset(Dataset):
    """Graphs of fgat_v3 manifest entries, with y from the manifest label."""

    def __init__(self, entries: list[dict], root: Path = ROOT):
        self.entries = [dict(e) for e in entries]
        self._cache = []
        self._exact = []
        for e in self.entries:
            if e.get("label") not in (0, 1, 2, 3):
                raise D.DatasetIntegrityError(f"{e.get('function_id')}: no supervised label")
            raw = (root / e["graph_path"]).read_bytes()
            if _sha256_bytes(raw) != e["graph_file_sha256"]:
                raise D.DatasetIntegrityError(f"{e['graph_path']}: file sha256 differs from manifest")
            data = D.unpack(torch.load(io.BytesIO(raw), weights_only=True), e["label"])
            got = G.model_input_hash(data)
            if got != e["model_input_sha256"]:
                raise D.DatasetIntegrityError(f"{e['function_id']}: model input {got[:12]} != "
                                              f"manifest {e['model_input_sha256'][:12]}")
            data.function_id = e["function_id"]
            self._cache.append(data)
            self._exact.append(D.exact_input_hash(data))

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        data = self._cache[idx]
        if D.exact_input_hash(data) != self._exact[idx] or \
                int(data.y.item()) != self.entries[idx]["label"] or \
                data.function_id != self.entries[idx]["function_id"]:
            raise D.DatasetIntegrityError(
                f"{self.entries[idx]['function_id']}: graph changed after loading")
        return data.clone()

    def verify_all(self) -> None:
        for i in range(len(self)):
            self[i]

    @property
    def graph_ids(self) -> list[str]:
        return [e["function_id"] for e in self.entries]


# -------------------------------------------------------------- grouping ----

def group_components(entries: list[dict]) -> list[list[dict]]:
    """Connected components over family_id and evidence unit.

    Two entries are in one group if they share a family or a (non-null)
    evidence unit, transitively. Groups are returned in first-occurrence
    order of the manifest.
    """
    parent: dict[str, str] = {}

    def find(a: str) -> str:
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for e in entries:
        f = find("F:" + e["family_id"])
        if e.get("unit"):
            parent[find("U:" + e["unit"])] = f
    groups: dict[str, list[dict]] = defaultdict(list)
    order: list[str] = []
    for e in entries:
        r = find("F:" + e["family_id"])
        if r not in groups:
            order.append(r)
        groups[r].append(e)
    return [groups[r] for r in order]


def _group_keys(group: list[dict]) -> dict[str, set]:
    return {"families": {e["family_id"] for e in group},
            "units": {e["unit"] for e in group if e.get("unit")}}


def _select_groups(groups: list[list[dict]], order: list[int], budget: int,
                   classes: tuple[int, ...]) -> list[int]:
    """Whole groups up to `budget` graphs: first one group per class in `classes`
    (rarest first, earliest in `order` that fits), then the rest in `order`."""
    chosen: list[int] = []
    used = 0
    for c in classes:
        if any(c in {e["label"] for e in groups[i]} for i in chosen):
            continue
        for i in order:
            if i not in chosen and used + len(groups[i]) <= budget and \
                    c in {e["label"] for e in groups[i]}:
                chosen.append(i)
                used += len(groups[i])
                break
    for i in order:
        if i not in chosen and used + len(groups[i]) <= budget:
            chosen.append(i)
            used += len(groups[i])
    return chosen


def grouped_smoke_subset(entries: list[dict], subset: dict
                         ) -> tuple[list[list[dict]], list[dict], dict]:
    """Training groups and a hold-out set, disjoint by group, from `entries`.

    Hold-out rows whose model input also occurs in the training groups are
    dropped. Returns (training groups, hold-out entries, meta).
    """
    groups = group_components(entries)
    rng = np.random.default_rng(subset["seed"])
    order = [int(i) for i in rng.permutation(len(groups))]
    counts = Counter(e["label"] for e in entries)
    rare_first = tuple(sorted((c for c in counts if c != 0), key=lambda c: (counts[c], c)))
    held = _select_groups(groups, order, subset["max_holdout_graphs"], rare_first)
    rest = [i for i in order if i not in held]
    train = _select_groups(groups, rest, subset["max_train_graphs"], rare_first)
    train_groups = [groups[i] for i in train]
    train_inputs = {e["model_input_sha256"] for g in train_groups for e in g}
    held_rows = [e for i in held for e in groups[i]]
    kept = [e for e in held_rows if e["model_input_sha256"] not in train_inputs]
    tk = [_group_keys(g) for g in train_groups]
    hk = _group_keys(held_rows)
    meta = {
        "grouping": "connected components over family_id and evidence unit",
        "num_groups_in_pool": len(groups),
        "largest_group_in_pool": max(len(g) for g in groups),
        "train_groups": len(train_groups),
        "holdout_groups": len(held),
        "holdout_families": sorted(hk["families"]),
        "holdout_dropped_as_input_duplicate_of_train": len(held_rows) - len(kept),
        "family_overlap_train_holdout": len(set().union(*[k["families"] for k in tk]) & hk["families"]),
        "unit_overlap_train_holdout": len(set().union(*[k["units"] for k in tk]) & hk["units"]),
    }
    return train_groups, kept, meta


def grouped_partition(groups: list[list[dict]], num_clients: int,
                      size_fractions: list[float] | None) -> tuple[list[list[dict]], dict]:
    """Assign whole groups to clients, largest group first, each to the client
    furthest below its target size. Deterministic for a given group order."""
    fr = size_fractions or [1.0] * num_clients
    if len(fr) != num_clients:
        raise ValueError("clients.size_fractions must have one entry per client")
    total = sum(len(g) for g in groups)
    targets = [f / float(sum(fr)) * total for f in fr]
    parts: list[list[dict]] = [[] for _ in range(num_clients)]
    order = sorted(range(len(groups)), key=lambda i: (-len(groups[i]), i))
    for i in order:
        k = max(range(num_clients), key=lambda c: (targets[c] - len(parts[c]), -c))
        parts[k].extend(groups[i])
    if any(not p for p in parts):
        raise ValueError(f"grouped partition leaves a client without data "
                         f"({len(groups)} groups for {num_clients} clients)")
    fam = [{e["family_id"] for e in p} for p in parts]
    units = [{e["unit"] for e in p if e.get("unit")} for p in parts]
    inputs = [{e["model_input_sha256"] for e in p} for p in parts]
    cross = lambda sets: sum(len(sets[a] & sets[b]) for a in range(len(sets))
                             for b in range(a + 1, len(sets)))
    meta = {"targets": [round(t, 2) for t in targets], "sizes": [len(p) for p in parts],
            "groups_per_client": [0] * num_clients,
            "family_overlap_between_clients": cross(fam),
            "unit_overlap_between_clients": cross(units),
            "model_input_overlap_between_clients": cross(inputs),
            "feasible_unequal": len({len(p) for p in parts}) == num_clients}
    for i in order:
        fid = groups[i][0]["function_id"]
        for c, p in enumerate(parts):
            if any(e["function_id"] == fid for e in p):
                meta["groups_per_client"][c] += 1
                break
    return parts, meta


def _class_counts(entries: list[dict]) -> dict[int, int]:
    return dict(sorted(Counter(int(e["label"]) for e in entries).items()))


def build_v3_federated_datasets(split_dir: str | Path, num_clients: int,
                                size_fractions: list[float] | None = None,
                                selection_split: str = "val", load_test: bool = True,
                                subset: dict | None = None,
                                root: Path = ROOT) -> dict:
    """Per-client datasets, a selection set and optionally the test set.

    With `subset` only train.json and client_train.json are read; the
    selection set is a group-disjoint hold-out of client_train and val and
    test are not opened.
    """
    from .provenance import ids_sha256
    pool = read_manifest_v3(split_dir, "client_train")["entries"]
    subset_meta = None
    if subset:
        train_groups, selection_entries, subset_meta = grouped_smoke_subset(pool, subset)
        selection_split = "smoke_holdout_from_client_train"
        load_test = False
    else:
        if selection_split != "val":
            raise ValueError("selection_split must be 'val' outside smoke runs")
        train_groups = group_components(pool)
        selection_entries = read_manifest_v3(split_dir, "val")["entries"]
    parts, part_meta = grouped_partition(train_groups, num_clients, size_fractions)
    clients = [V3ManifestDataset(p, root) for p in parts]
    selection = V3ManifestDataset(selection_entries, root)
    test = (V3ManifestDataset(read_manifest_v3(split_dir, "test")["entries"], root)
            if load_test else None)
    training_ids = [gid for ds in clients for gid in ds.graph_ids]
    info = {
        "client_split": "client_train", "partition": "grouped", "size_fractions": size_fractions,
        "subset": subset, "subset_meta": subset_meta, "partition_meta": part_meta,
        "clients": [{"num_graphs": len(ds), "class_counts": _class_counts(ds.entries),
                     "graph_ids_sha256": ids_sha256(ds.graph_ids)} for ds in clients],
        "training_graph_ids_sha256": ids_sha256(training_ids),
        "selection_split": selection_split, "selection_num_graphs": len(selection),
        "selection_class_counts": _class_counts(selection.entries),
        "selection_graph_ids_sha256": ids_sha256(selection.graph_ids),
        "test_loaded": test is not None,
        "manifests_opened": ["train", "client_train"] + ([] if subset else ["val"])
                            + (["test"] if test is not None else []),
    }
    return {"clients": clients, "selection": selection, "test": test,
            "training_graph_ids": training_ids, "info": info}


# ------------------------------------------------- full-training mode ----
#
# dataset.population = "full_training_v1" (exploratory_protocol_v1). All rows
# of the frozen training population are used; there is no row cap, no smoke
# hold-out and no component grouping. Each complete source family is one
# ownership block; evidence units and equivalent inputs may be shared between
# clients and are reported, not merged. Smoke configurations (dataset.subset)
# and build_v3_federated_datasets() are unchanged.

FULL_TRAINING_POPULATION = "full_training_v1"
FAMILY_OWNERSHIP = "source_family"
FULL_TRAINING_VIEWS = ("all_clients", "pooled", "client")


def source_of(function_id: str) -> str:
    """Source dataset of a row: the first path component of its function_id."""
    return function_id.split("/", 1)[0]


def canonical_json_sha256(obj: Any) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def family_source_stratified_allocation(entries: list[dict], num_clients: int, seed: int
                                        ) -> tuple[list[int], dict]:
    """Assign every complete family to one client; return (client per row, record).

    Procedure (deterministic for a given manifest and seed):
      1. Families are keyed by family_id; a family whose rows come from more
         than one source dataset is refused.
      2. Strata are the source datasets, processed by descending row count,
         ties by source name.
      3. One numpy default_rng(seed) is created. Per stratum, the family ids
         sorted lexicographically are permuted with rng.permutation; the
         permuted list is then stably sorted by descending family size, so
         the permutation only orders families of equal size.
      4. Each family goes to the client with the fewest rows of that stratum
         so far; ties by fewest rows overall, then lowest client index.
    No row is dropped and no family is split. Rows keep manifest order.
    """
    if num_clients < 1:
        raise ValueError("num_clients must be >= 1")
    fam_rows: dict[str, list[int]] = defaultdict(list)
    for i, e in enumerate(entries):
        fam_rows[e["family_id"]].append(i)
    fam_source: dict[str, str] = {}
    for f, rows in fam_rows.items():
        srcs = {source_of(entries[i]["function_id"]) for i in rows}
        if len(srcs) != 1:
            raise V3IntegrationError(f"family {f} spans source datasets {sorted(srcs)}")
        fam_source[f] = srcs.pop()
    stratum_rows = Counter(source_of(e["function_id"]) for e in entries)
    strata = sorted(stratum_rows, key=lambda s: (-stratum_rows[s], s))
    rng = np.random.default_rng(seed)
    per_stratum = [[0] * num_clients for _ in strata]
    total = [0] * num_clients
    family_client: dict[str, int] = {}
    order_record = []
    for si, s in enumerate(strata):
        fams = sorted(f for f in fam_rows if fam_source[f] == s)
        perm = [fams[int(j)] for j in rng.permutation(len(fams))]
        ordered = [perm[j] for j in sorted(range(len(perm)),
                                           key=lambda j: (-len(fam_rows[perm[j]]), j))]
        for f in ordered:
            n = len(fam_rows[f])
            k = min(range(num_clients), key=lambda c: (per_stratum[si][c], total[c], c))
            family_client[f] = k
            per_stratum[si][k] += n
            total[k] += n
            order_record.append([s, f, n, k])
    client_of_row = [family_client[e["family_id"]] for e in entries]
    record = {
        "method": "family_source_stratified_greedy_v1",
        "seed": seed, "num_clients": num_clients, "strata_order": strata,
        "tie_breaking": ("within a stratum: rng.permutation(seed) of sorted family ids, then "
                         "stable sort by descending family size; target client: fewest rows "
                         "of the stratum, then fewest rows overall, then lowest index"),
        "assignment_order": order_record,
        "family_client": dict(sorted(family_client.items())),
        "assignment_sha256": assignment_sha256(entries, client_of_row),
    }
    return client_of_row, record


def assignment_sha256(entries: list[dict], client_of_row: list[int]) -> str:
    """Hash of [[function_id, client_index], ...] in manifest order."""
    return canonical_json_sha256([[e["function_id"], int(k)]
                                  for e, k in zip(entries, client_of_row)])


def full_training_view(cfg_dataset: dict, num_clients: int) -> tuple[str, int | None]:
    """(view, client index) from dataset.training_view: 'all_clients',
    'pooled' or 'client_NN'."""
    v = cfg_dataset.get("training_view")
    if v in ("all_clients", "pooled"):
        return v, None
    if isinstance(v, str) and v.startswith("client_") and v[7:].isdigit():
        k = int(v[7:])
        if k >= num_clients:
            raise V3IntegrationError(f"training_view {v!r}: only {num_clients} allocation clients")
        return "client", k
    raise V3IntegrationError(f"dataset.training_view={v!r}; use all_clients, pooled or client_NN")


def build_v3_full_training_datasets(split_dir: str | Path, allocation_clients: int,
                                    allocation_seed: int, training_view: str,
                                    view_client: int | None = None,
                                    expected_assignment_sha256: str | None = None,
                                    batch_size: int | None = None,
                                    max_steps_per_round: int | None = None,
                                    load_graphs: bool = True,
                                    root: Path = ROOT) -> dict:
    """Training datasets of the full frozen training population (no selection set).

    Reads train.json and client_train.json only (both verified); val, test
    and fltrust_root are not opened and no selection or test set is built.
    training_view: 'all_clients' -> one dataset per allocation client;
    'pooled' -> one dataset with every row; 'client' -> client view_client
    only. If batch_size and max_steps_per_round are given, a cap below one
    complete epoch of any returned dataset is refused.
    """
    from .provenance import ids_sha256
    train = read_manifest_v3(split_dir, "train")
    pool_doc = read_manifest_v3(split_dir, "client_train")
    pool = pool_doc["entries"]
    if pool_doc["manifest_sha256"] != train["manifest_sha256"] or \
            Counter(e["function_id"] for e in pool) != Counter(e["function_id"] for e in train["entries"]):
        raise V3IntegrationError("client_train is not the frozen training population")
    client_of_row, alloc = family_source_stratified_allocation(pool, allocation_clients,
                                                               allocation_seed)
    if expected_assignment_sha256 is not None and \
            alloc["assignment_sha256"] != expected_assignment_sha256:
        raise V3IntegrationError(f"assignment {alloc['assignment_sha256'][:12]} differs from "
                                 f"the frozen {expected_assignment_sha256[:12]}")
    parts = [[e for e, k in zip(pool, client_of_row) if k == c] for c in range(allocation_clients)]
    assigned = Counter(e["function_id"] for p in parts for e in p)
    if assigned != Counter(e["function_id"] for e in train["entries"]) or \
            sum(len(p) for p in parts) != len(train["entries"]):
        raise V3IntegrationError("assigned rows are not the training multiset")
    if any(not p for p in parts):
        raise V3IntegrationError("allocation leaves a client without data")
    if training_view == "all_clients":
        views = parts
    elif training_view == "pooled":
        views = [list(pool)]
    elif training_view == "client" and view_client is not None:
        views = [parts[view_client]]
    else:
        raise V3IntegrationError(f"training_view {training_view!r} / client {view_client!r}")
    if batch_size is not None and max_steps_per_round is not None:
        need = max(-(-len(v) // batch_size) for v in views)
        if max_steps_per_round < need:
            raise V3IntegrationError(f"max_steps_per_round={max_steps_per_round} truncates the "
                                     f"epoch ({need} batches of {batch_size})")
    datasets = [V3ManifestDataset(v, root) for v in views] if load_graphs else None
    info = {
        "client_split": "client_train", "population": FULL_TRAINING_POPULATION,
        "ownership": FAMILY_OWNERSHIP, "partition": alloc["method"],
        "allocation_clients": allocation_clients, "allocation_seed": allocation_seed,
        "assignment_sha256": alloc["assignment_sha256"],
        "training_view": training_view if view_client is None else f"client_{view_client:02d}",
        "subset": None, "subset_meta": None,
        "clients": [{"num_graphs": len(v), "class_counts": _class_counts(v),
                     "source_counts": dict(sorted(Counter(source_of(e["function_id"])
                                                          for e in v).items())),
                     "graph_ids_sha256": ids_sha256([e["function_id"] for e in v])}
                    for v in views],
        "training_graph_ids_sha256": ids_sha256([e["function_id"] for v in views for e in v]),
        "selection_split": None, "selection_num_graphs": 0, "test_loaded": False,
        "manifests_opened": ["train", "client_train"],
    }
    return {"clients": datasets, "views": views, "parts": parts,
            "client_of_row": client_of_row, "pool": pool, "allocation": alloc,
            "selection": None, "test": None, "info": info,
            "training_graph_ids": [e["function_id"] for v in views for e in v]}


# ---------------------------------------------------------------- source ----

class SourceIndex:
    """function_id -> local contract source, verified against the v3 build record."""

    def __init__(self, sources_file: Path = SOURCES_FILE, root: Path = ROOT):
        self.root = root
        self.sources = {s["source_id"]: s for s in json.loads(Path(sources_file).read_text())}
        self._file_sha: dict[str, str] = {}

    def resolve(self, function_id: str, manifest_source_sha256: str) -> tuple[str, str]:
        """Return (source_sha256, "") if the file on disk matches both records,
        else ("", reason)."""
        source_id, sep, _ = function_id.rpartition("#")
        rec = self.sources.get(source_id) if sep else None
        if rec is None:
            return "", f"no source record for {function_id}"
        path = self.root / rec["path"]
        if not path.is_file():
            return "", f"source file missing: {rec['path']}"
        if rec["path"] not in self._file_sha:
            self._file_sha[rec["path"]] = _sha256_bytes(path.read_bytes())
        actual = self._file_sha[rec["path"]]
        if not (actual == rec["source_sha256"] == manifest_source_sha256):
            return "", (f"source bytes {actual[:12]} / build record {rec['source_sha256'][:12]} "
                        f"/ manifest {manifest_source_sha256[:12]} disagree")
        return actual, ""


# ------------------------------------------------------------ checkpoints ---

def load_run_checkpoint_v3(path: str | Path, model_factory: Callable[[], nn.Module]):
    """Load a checkpoint written by a v3 FL run; refuse anything else.

    Requires the provenance sidecar, its file hash, the same architecture
    identity as model_factory(), and the recorded raw and production state
    digests. Returns (model, sidecar).
    """
    from . import model_binding as mb
    from .hashing import hash_state_dict
    from .provenance import CheckpointProvenanceError, sha256_file, sidecar_path
    path = Path(path)
    side = sidecar_path(path)
    if not side.is_file():
        raise CheckpointProvenanceError(f"{path}: no provenance sidecar (historical or foreign)")
    meta = json.loads(side.read_text())
    if meta.get("checkpoint_sha256") != sha256_file(path):
        raise CheckpointProvenanceError(f"{path}: file sha256 does not match sidecar")
    want = model_factory().identity()["identity_sha256"]
    got = (meta.get("model_architecture_identity") or {}).get("identity_sha256")
    if got != want:
        raise CheckpointProvenanceError(f"{path}: architecture identity {str(got)[:12]} is not "
                                        f"{want[:12]}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise CheckpointProvenanceError(f"{path}: not a plain state dict")
    model, loaded = mb.load_exact(model_factory, state)
    if mb.raw_state_digest(loaded) != meta.get("model_state_raw_sha256") or \
            hash_state_dict(loaded) != meta.get("model_state_sha256"):
        raise mb.ModelBindingError(f"{path}: loaded state differs from the sidecar's identity")
    return model, meta
