"""Exploratory protocol v1: freeze the three-client family-atomic assignment.

Reads data/splits/fgat_v3/{train,client_train}.json only (verified against
SHA256SUMS); val, test and fltrust_root are not opened. No model is built and
no graph file is loaded (graph loading and input-hash re-verification happen
in scripts/explv1_dry_run.py).

    python -B scripts/explv1_build_allocation.py

Writes (refuses to overwrite) exploratory_protocol_v1/assignment/* and
exploratory_protocol_v1/allocation_report.json.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.fgat_v3_federated import (build_v3_full_training_datasets,  # noqa: E402
                                   canonical_json_sha256, read_manifest_v3, source_of)

SPLIT_DIR = ROOT / "data/splits/fgat_v3"
OUT = ROOT / "exploratory_protocol_v1"
CLIENTS = 3
ALLOCATION_SEED = 20261126
BATCH_SIZE = 16
STAGES = 5
NUM_CLASSES = 4
EXPECTED_CLASS_COUNTS = {0: 6243, 1: 588, 2: 208, 3: 337}
EXPECTED_ROWS = 7376

EQUIVALENCE = {
    "E1_exact_model_input": {
        "field": "model_input_sha256",
        "definition": ("sha256 over representation version, node-feature dtype/shape/bytes and "
                       "the lexicographically sorted multiset of typed edges "
                       "(src/graph_v3.py model_input_hash); rows with equal values present "
                       "identical tensors to the model"),
    },
    "E2_typed_isomorphism_class": {
        "field": "isomorphic_input",
        "definition": ("union-find over model_input_sha256 values whose typed WL hashes are equal "
                       "and which pass a VF2 typed-isomorphism check "
                       "(scripts/build_function_graphs_v3.py); rows in one class are the same "
                       "typed graph up to node renumbering"),
    },
}


def write_new(path: Path, obj) -> str:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, indent=1, sort_keys=False) + "\n").encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def hist(counter: Counter) -> dict:
    """{group size: number of groups} for a Counter of group -> rows."""
    return {str(k): v for k, v in sorted(Counter(counter.values()).items())}


def label_conflicts(rows: list[dict], field: str) -> int:
    lab = defaultdict(set)
    for e in rows:
        lab[e[field]].add(e["label"])
    return sum(1 for s in lab.values() if len(s) > 1)


def batches(n: int) -> dict:
    full, last = divmod(n, BATCH_SIZE)
    return {"batches_per_epoch": math.ceil(n / BATCH_SIZE),
            "full_batches": full, "last_batch_size": last if last else BATCH_SIZE,
            "row_visits_per_epoch": n, "row_visits_over_schedule": STAGES * n}


def client_record(k: int, rows: list[dict]) -> dict:
    fam = Counter(e["family_id"] for e in rows)
    units = Counter(e["unit"] for e in rows if e["unit"] is not None)
    rec = {
        "client": f"client_{k:02d}", "rows": len(rows),
        "source_counts": dict(sorted(Counter(source_of(e["function_id"]) for e in rows).items())),
        "class_counts": {str(c): sum(1 for e in rows if e["label"] == c) for c in range(NUM_CLASSES)},
        "families": len(fam),
        "families_by_source": dict(sorted(Counter(
            {e["family_id"]: source_of(e["function_id"]) for e in rows}.values()).items())),
        "family_sizes": dict(sorted(fam.items())),
        "evidence_units": len(units),
        "rows_with_evidence_unit": sum(units.values()),
        "rows_without_evidence_unit": sum(1 for e in rows if e["unit"] is None),
        "evidence_unit_rows": dict(sorted(units.items())),
        "distinct_inputs": {}, "repeated_input_multiplicity": {},
        "label_inconsistent_groups": {},
        "exposure": batches(len(rows)),
    }
    for name, spec in EQUIVALENCE.items():
        g = Counter(e[spec["field"]] for e in rows)
        rec["distinct_inputs"][name] = len(g)
        rec["repeated_input_multiplicity"][name] = {
            "groups_by_size": hist(g),
            "groups_with_more_than_one_row": sum(1 for v in g.values() if v > 1),
            "rows_in_repeated_groups": sum(v for v in g.values() if v > 1),
            "max_group_size": max(g.values()),
        }
        rec["label_inconsistent_groups"][name] = label_conflicts(rows, spec["field"])
    return rec


def overlap(parts: list[list[dict]], key) -> dict:
    where = defaultdict(set)
    for k, rows in enumerate(parts):
        for e in rows:
            v = key(e)
            if v is not None:
                where[v].add(k)
    shared = {v for v, ks in where.items() if len(ks) > 1}
    part_rows = [sum(1 for e in rows if key(e) in shared) for rows in parts]
    pair = {}
    for a, b in combinations(range(len(parts)), 2):
        both = {v for v in shared if a in where[v] and b in where[v]}
        pair[f"client_{a:02d}&client_{b:02d}"] = {
            "shared_groups": len(both),
            f"rows_client_{a:02d}": sum(1 for e in parts[a] if key(e) in both),
            f"rows_client_{b:02d}": sum(1 for e in parts[b] if key(e) in both),
        }
    return {
        "distinct_groups_total": len(where),
        "distinct_shared_groups": len(shared),
        "shared_groups_by_number_of_clients": {str(n): sum(1 for v in shared if len(where[v]) == n)
                                               for n in range(2, len(parts) + 1)},
        "participating_rows_total": sum(part_rows),
        "participating_rows_per_client": {f"client_{k:02d}": n for k, n in enumerate(part_rows)},
        "pairwise": pair,
    }


def main() -> None:
    train = read_manifest_v3(SPLIT_DIR, "train")
    b = build_v3_full_training_datasets(SPLIT_DIR, CLIENTS, ALLOCATION_SEED, "all_clients",
                                        batch_size=BATCH_SIZE, load_graphs=False, root=ROOT)
    pool, parts, alloc, cor = b["pool"], b["parts"], b["allocation"], b["client_of_row"]

    # ---- multiset assertions against the frozen training manifest
    t_ids = Counter(e["function_id"] for e in train["entries"])
    a_ids = Counter(e["function_id"] for p in parts for e in p)
    t_cls = Counter(e["label"] for e in train["entries"])
    a_cls = Counter(e["label"] for p in parts for e in p)
    t_src = Counter(source_of(e["function_id"]) for e in train["entries"])
    a_src = Counter(source_of(e["function_id"]) for p in parts for e in p)
    per_row_clients = defaultdict(set)
    for k, p in enumerate(parts):
        for e in p:
            per_row_clients[e["function_id"]].add(k)
    fam_clients = defaultdict(set)
    for k, p in enumerate(parts):
        for e in p:
            fam_clients[e["family_id"]].add(k)
    checks = {
        "assigned_rows": sum(len(p) for p in parts),
        "assigned_rows_equals_7376": sum(len(p) for p in parts) == EXPECTED_ROWS == len(train["entries"]),
        "assigned_multiset_equals_train_multiset": a_ids == t_ids,
        "train_function_ids_unique": max(t_ids.values()) == 1,
        "missing_rows": sorted(set(t_ids) - set(a_ids)),
        "multiply_assigned_rows": sorted(f for f, ks in per_row_clients.items()
                                         if len(ks) > 1 or a_ids[f] > t_ids[f]),
        "class_counts_train": {str(c): t_cls[c] for c in range(NUM_CLASSES)},
        "class_counts_assigned": {str(c): a_cls[c] for c in range(NUM_CLASSES)},
        "class_counts_preserved": a_cls == t_cls,
        "class_counts_equal_declared": {c: t_cls[c] for c in range(NUM_CLASSES)} == EXPECTED_CLASS_COUNTS,
        "source_counts_train": dict(sorted(t_src.items())),
        "source_counts_assigned": dict(sorted(a_src.items())),
        "source_counts_preserved": a_src == t_src,
        "families_total": len(fam_clients),
        "families_split_across_clients": sorted(f for f, ks in fam_clients.items() if len(ks) > 1),
        "every_client_nonempty": all(parts),
        "every_client_has_every_source": all(set(Counter(source_of(e["function_id"]) for e in p))
                                             == set(t_src) for p in parts),
    }
    assert checks["assigned_rows_equals_7376"]
    assert checks["assigned_multiset_equals_train_multiset"]
    assert checks["train_function_ids_unique"]
    assert not checks["missing_rows"] and not checks["multiply_assigned_rows"]
    assert checks["class_counts_preserved"] and checks["class_counts_equal_declared"]
    assert checks["source_counts_preserved"]
    assert not checks["families_split_across_clients"]
    assert checks["every_client_nonempty"] and checks["every_client_has_every_source"]

    # ---- class weights N/(4 N_c) from training rows only (exact fractions kept)
    N = len(train["entries"])
    w_frac = {c: Fraction(N, NUM_CLASSES * t_cls[c]) for c in range(NUM_CLASSES)}
    class_weights = {
        "formula": "w_c = N / (4 * N_c), N and N_c counted over the 7,376 training rows",
        "N": N, "N_c": [t_cls[c] for c in range(NUM_CLASSES)],
        "exact": [f"{w_frac[c].numerator}/{w_frac[c].denominator}" for c in range(NUM_CLASSES)],
        "float64": [float(w_frac[c]) for c in range(NUM_CLASSES)],
        "repr": [repr(float(w_frac[c])) for c in range(NUM_CLASSES)],
        "applies_to": "every comparison condition (centralized, each local-only client, FedAvg)",
    }

    n_k = [len(p) for p in parts]
    fedavg_w = [{"exact": f"{Fraction(n, sum(n_k)).numerator}/{Fraction(n, sum(n_k)).denominator}",
                 "float64": n / sum(n_k)} for n in n_k]
    steps = {
        "centralized": {"per_stage": math.ceil(N / BATCH_SIZE),
                        "total": STAGES * math.ceil(N / BATCH_SIZE)},
        "local_only": {f"client_{k:02d}": {"per_stage": math.ceil(n / BATCH_SIZE),
                                           "total": STAGES * math.ceil(n / BATCH_SIZE)}
                       for k, n in enumerate(n_k)},
        "fedavg": {"per_round_per_client": [math.ceil(n / BATCH_SIZE) for n in n_k],
                   "per_round_sum": sum(math.ceil(n / BATCH_SIZE) for n in n_k),
                   "total": STAGES * sum(math.ceil(n / BATCH_SIZE) for n in n_k)},
    }
    steps["local_only"]["collective_total"] = sum(v["total"] for k, v in steps["local_only"].items()
                                                  if k.startswith("client_"))
    exposure = {
        "stages": STAGES, "epochs_per_stage": 1, "batch_size": BATCH_SIZE,
        "row_visits_per_condition": STAGES * N,
        "centralized_row_visits": STAGES * N,
        "local_only_row_visits_collective": STAGES * sum(n_k),
        "fedavg_row_visits": STAGES * sum(n_k),
        "optimizer_steps_expected": steps,
        "note": ("row visits are matched (5 per assigned row); optimizer-step counts differ "
                 "between conditions and are not matched; elapsed time is not measured or matched"),
    }
    assert exposure["centralized_row_visits"] == exposure["fedavg_row_visits"] == \
        exposure["local_only_row_visits_collective"] == 36880

    report = {
        "protocol": "exploratory_protocol_v1",
        "confirmatory_eligible": False,
        "population": {
            "split_dir": "data/splits/fgat_v3",
            "manifests_opened": ["train", "client_train"],
            "train_manifest_sha256": train["manifest_sha256"],
            "client_train_manifest_sha256": read_manifest_v3(SPLIT_DIR, "client_train")["manifest_sha256"],
            "rows": N,
        },
        "allocation": {k: v for k, v in alloc.items() if k not in ("assignment_order", "family_client")},
        "assignment_sha256": alloc["assignment_sha256"],
        "assignment_sha256_definition": ("sha256 of canonical JSON [[function_id, client_index], ...] "
                                         "in train-manifest order, separators (',', ':')"),
        "checks": checks,
        "equivalence_criteria": EQUIVALENCE,
        "clients": [client_record(k, p) for k, p in enumerate(parts)],
        "cross_client_overlap": {
            "families": overlap(parts, lambda e: e["family_id"]),
            "evidence_units": overlap(parts, lambda e: e["unit"]),
            "E1_exact_model_input": overlap(parts, lambda e: e["model_input_sha256"]),
            "E2_typed_isomorphism_class": overlap(parts, lambda e: e["isomorphic_input"]),
            "note": ("shared evidence units and equivalent inputs between training clients are "
                     "permitted by the protocol and reported, not removed"),
        },
        "class_weights": class_weights,
        "fedavg_weights": {"formula": "n_k / sum_j n_j, n_k = assigned rows of client k (repeated "
                                      "rows counted)", "n_k": n_k, "weights": fedavg_w},
        "exposure": exposure,
    }
    assert report["cross_client_overlap"]["families"]["distinct_shared_groups"] == 0

    files = {}
    for k, p in enumerate(parts):
        rows = [{"function_id": e["function_id"], "family_id": e["family_id"],
                 "source": source_of(e["function_id"]), "label": e["label"], "unit": e["unit"],
                 "model_input_sha256": e["model_input_sha256"],
                 "isomorphic_input": e["isomorphic_input"],
                 "graph_file_sha256": e["graph_file_sha256"]} for e in p]
        doc = {"protocol": "exploratory_protocol_v1", "client": f"client_{k:02d}",
               "assignment_sha256": alloc["assignment_sha256"],
               "train_manifest_sha256": train["manifest_sha256"],
               "rows": len(rows), "rows_order": "train-manifest order",
               "rows_sha256": canonical_json_sha256(rows), "entries": rows}
        files[f"assignment/client_{k:02d}.json"] = write_new(OUT / f"assignment/client_{k:02d}.json", doc)
    assignment = {
        "protocol": "exploratory_protocol_v1",
        "train_manifest_sha256": train["manifest_sha256"],
        "assignment_sha256": alloc["assignment_sha256"],
        "allocation": alloc,
        "row_client": [[e["function_id"], int(k)] for e, k in zip(pool, cor)],
    }
    assert canonical_json_sha256(assignment["row_client"]) == alloc["assignment_sha256"]
    files["assignment/assignment.json"] = write_new(OUT / "assignment/assignment.json", assignment)
    report["files_written_sha256"] = dict(files)
    write_new(OUT / "allocation_report.json", report)
    print(json.dumps({"assignment_sha256": alloc["assignment_sha256"], "rows": n_k,
                      "files": files}, indent=1))


if __name__ == "__main__":
    main()
