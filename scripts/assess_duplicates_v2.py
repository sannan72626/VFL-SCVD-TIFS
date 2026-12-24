"""Duplicate and near-duplicate assessment before and after the Phase 2B repair.

Populations
  before_all     the 18,878 historical graphs (data/function_manifest_slither.json),
                 classes = historical manifest label
  before_usable  the 7,774 fgat_v1 usable graphs (misattributed copies removed)
  after_all      every function_graphs_v2 function, class = ledger status/label
  after_usable   v2 functions with a positive or negative ledger decision

Identity levels (strict to loose; see src/graph_identity.py)
  content            x, edge_index and edge_attr bytes (file identity)
  exact_input        x and edge_index bytes: what FunctionGAT reads
  canonical_input    x plus the edge multiset (edge order cannot matter)
  isomorphic_input   canonical inputs merged when VF2 confirms isomorphism
                     (checked only inside WL-collision groups)
  wl_input           WL hash: near-duplicate signal, not proof
  function_text      normalised function source with digit runs masked:
                     near-duplicate signal for source clones

Historical graphs reuse the hashes of the v2 function they reproduce bit for
bit (scripts/resolve_labels_v2.py checks that all 18,878 do).

Run: env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B scripts/assess_duplicates_v2.py
Writes <v2>/model_inputs.json and <v2>/duplicates_report.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.graph_identity import isomorphic, wl_model_input_hash  # noqa: E402
from src.source_registry import normalise_template, sha256_bytes  # noqa: E402
from src.splits import UnionFind  # noqa: E402

CLASS = {0: "no_known_bug", 1: "reentrancy", 2: "arithmetic", 3: "timestamp"}


def model_inputs(v2: Path, functions: list[dict]) -> dict[str, dict]:
    """WL hash, function-text hash and isomorphism class of every v2 function."""
    cache = v2 / "model_inputs.json"
    out, graphs = {}, {}
    src_cache: dict[str, bytes] = {}
    for f in functions:
        data = torch.load(ROOT / f["graph_path"], weights_only=False)
        graphs[f["function_id"]] = data
        raw = src_cache.setdefault(f["path"], (ROOT / f["path"]).read_bytes())
        text = raw[f["start_byte"]:f["end_byte"]].decode("utf-8", errors="replace")
        out[f["function_id"]] = {
            "wl_input": wl_model_input_hash(data),
            "function_text": sha256_bytes(normalise_template(text).encode())[:16],
        }
    # Isomorphism classes: canonical inputs merged only on a confirmed VF2 match.
    by_canon = {f["canonical_model_input_sha256"]: f["function_id"] for f in functions}
    by_wl = defaultdict(set)
    for f in functions:
        by_wl[out[f["function_id"]]["wl_input"]].add(f["canonical_model_input_sha256"])
    uf = UnionFind(by_canon)
    checks = Counter()
    for canons in by_wl.values():
        canons = sorted(canons)
        for i, a in enumerate(canons):
            for b in canons[i + 1:]:
                if uf.find(a) == uf.find(b):
                    continue
                iso = isomorphic(graphs[by_canon[a]], graphs[by_canon[b]])
                checks["isomorphic" if iso else "not_isomorphic"] += 1
                if iso:
                    uf.union(a, b)
    for f in functions:
        out[f["function_id"]]["isomorphic_input"] = uf.find(f["canonical_model_input_sha256"])
    with open(cache, "w") as fh:
        json.dump({"isomorphism_checks_in_wl_groups": dict(checks), "functions": out}, fh)
    return out


def describe(rows: list[dict]) -> dict:
    """Counts at every identity level, overall and by class, family and template."""
    levels = ("content", "exact_input", "canonical_input", "isomorphic_input", "wl_input",
              "function_text")
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["cls"]].append(r)
    groups = defaultdict(list)
    for r in rows:
        groups[r["canonical_input"]].append(r)
    multi = [g for g in groups.values() if len(g) > 1]
    tmpl = defaultdict(set)
    for r in rows:
        for t in r.get("templates") or ():
            tmpl[r["cls"]].add(t)
    return {
        "rows": len(rows),
        "distinct": {lv: len({r[lv] for r in rows}) for lv in levels},
        "by_class": {c: {"rows": len(rs), "families": len({r["family"] for r in rs}),
                         "source_files": len({r["source"] for r in rs}),
                         "templates": len(tmpl.get(c, ())),
                         **{lv: len({r[lv] for r in rs}) for lv in levels}}
                     for c, rs in sorted(by_class.items(), key=lambda kv: str(kv[0]))},
        "edge_attr_only_differences": len({r["content"] for r in rows}) -
                                      len({r["exact_input"] for r in rows}),
        "edge_order_only_differences": len({r["exact_input"] for r in rows}) -
                                       len({r["canonical_input"] for r in rows}),
        "canonical_input_groups_with_copies": len(multi),
        "redundant_copies": sum(len(g) - 1 for g in multi),
        "cross_family_input_groups": sum(len({r["family"] for r in g}) > 1 for g in multi),
        "cross_class_input_groups": sum(len({r["cls"] for r in g}) > 1 for g in multi),
        "cross_dataset_input_groups": sum(len({r["dataset"] for r in g}) > 1 for g in multi),
        "largest_input_group": max((len(g) for g in groups.values()), default=0),
    }


def main(v2: Path) -> dict:
    functions = json.loads((v2 / "functions.json").read_text())
    ledger = {r["function_id"]: r for r in json.loads((v2 / "label_ledger.json").read_text())}
    hist = json.loads((v2 / "historical_label_ledger.json").read_text())
    mi = model_inputs(v2, functions)

    def v2_row(f: dict, cls) -> dict:
        lr = ledger[f["function_id"]]
        return {"cls": cls, "family": f["family"], "source": f["path"], "dataset": f["dataset"],
                "content": f["content_sha256"], "exact_input": f["exact_model_input_sha256"],
                "canonical_input": f["canonical_model_input_sha256"],
                "templates": lr["templates"], **mi[f["function_id"]]}

    fn_by_id = {f["function_id"]: f for f in functions}
    after_all = [v2_row(f, ledger[f["function_id"]]["status"] if ledger[f["function_id"]]["label"]
                        is None else ledger[f["function_id"]]["label"]) for f in functions]
    after_usable = [r for r in after_all if isinstance(r["cls"], int)]

    def hist_row(h: dict) -> dict:
        r = v2_row(fn_by_id[h["v2_function_id"]], h["manifest_label"])
        # Historical identity: the family/source the record claims, not the file parsed.
        r["source"] = h["claimed_source"]
        r["family"] = "solidifi_base_" + Path(h["claimed_source"]).stem.split("_")[1] \
            if "/solidifi_repo/" in h["claimed_source"] else "smartbugs_" + Path(h["claimed_source"]).stem
        r["templates"] = []
        return r

    before_all = [hist_row(h) for h in hist]
    before_usable = [hist_row(h) for h in hist if not h["misattributed"]]

    report = {
        "populations": {name: describe(rows) for name, rows in (
            ("before_all", before_all), ("before_usable", before_usable),
            ("after_all", after_all), ("after_usable", after_usable))},
        "isomorphism_checks_in_wl_groups":
            json.loads((v2 / "model_inputs.json").read_text())["isomorphism_checks_in_wl_groups"],
        "notes": [
            "before_* classes are historical manifest labels; after_* classes are ledger labels "
            "(positive/negative) or the ledger status (out_of_task/unresolved).",
            "edge_attr_only_differences counts stored graphs that are distinct files but the same "
            "FunctionGAT input.",
            "wl_input and function_text are near-duplicate signals; equal values do not prove "
            "equivalence and unequal values do not prove independence.",
        ],
    }
    with open(v2 / "duplicates_report.json", "w") as f:
        json.dump(report, f, indent=1)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", default="data/function_graphs_v2")
    rep = main(ROOT / ap.parse_args().v2)
    for name, d in rep["populations"].items():
        print(name, d["rows"], d["distinct"])
        for c, v in d["by_class"].items():
            print("   ", c, v)
        print("   ", {k: v for k, v in d.items() if k not in ("rows", "distinct", "by_class")})
    print(rep["isomorphism_checks_in_wl_groups"])
