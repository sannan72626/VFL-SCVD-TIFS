"""Source-backed label ledger for function_graphs_v2 and the historical dataset (Phase 2B).

1. v2 ledger       every rebuilt function gets a decision from its own source's
                   ground truth (src/source_registry.label_function):
                   positive (1-3) | negative (0) | out_of_task | unresolved.
                   Two further quarantine rules apply afterwards:
                   * a SmartBugs negative whose file has an annotated line
                     outside every function is unresolved (the bug may live in
                     a declaration this function uses);
                   * every member of a group of identical model inputs
                     (canonical x + edge multiset) whose usable labels differ
                     is quarantined as input_label_conflict.
2. historical      each of the 18,878 historical graphs (fgat_v1 inventory) is
   ledger          matched to the function it was actually parsed from (same
                   source file, same fn_index, same content hash) and compared
                   with its stored y and its manifest label. Slither and the
                   contract-level label are recorded as evidence, never used as
                   ground truth.

Run: env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B scripts/resolve_labels_v2.py
Writes <v2>/label_ledger.json, <v2>/historical_label_ledger.json, <v2>/label_summary.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.source_registry import (  # noqa: E402
    SourceRef, label_function, smartbugs_annotations, solidifi_injections,
)

USABLE = ("positive", "negative")
_FN_IDX_RE = re.compile(r"_fn(\d+)_")


def _ref(src: dict) -> SourceRef:
    return SourceRef(src["dataset"], src["category"], src["path"], src["family"])


def v2_ledger(v2: Path) -> tuple[list[dict], dict]:
    sources = json.loads((v2 / "sources.json").read_text())
    functions = json.loads((v2 / "functions.json").read_text())
    by_source = defaultdict(list)
    for f in functions:
        by_source[f["source_id"]].append(f)

    ledger, span_stats = [], Counter()
    for src in sources:
        ref = _ref(src)
        raw = ref.abspath.read_bytes()
        fns = by_source[src["source_id"]]
        if ref.dataset == "solidifi":
            truth = solidifi_injections(ref)
            for inj in truth:
                inside = any(f["start_line"] <= inj.end and f["end_line"] >= inj.start for f in fns)
                span_stats[f"{'verified' if inj.verified else 'unverified'}"
                           f"_{'in_function' if inside else 'outside_functions'}"] += 1
            outside = []
        else:
            truth = smartbugs_annotations(ref)
            outside = [a for a in truth
                       if not any(f["start_line"] <= a.line <= f["end_line"] for f in fns)]
            span_stats["smartbugs_annotations"] += len(truth)
            span_stats["smartbugs_annotations_outside_functions"] += len(outside)
        for f in fns:
            text = raw[f["start_byte"]:f["end_byte"]].decode("utf-8", errors="replace")
            d = label_function(ref, f["start_line"], f["end_line"], text, truth)
            if d["status"] == "negative" and outside:
                d = {**d, "status": "unresolved", "label": None,
                     "reason": "file has annotated lines outside every function",
                     "file_annotations_outside_functions": [a.__dict__ for a in outside]}
            ledger.append({
                "function_id": f["function_id"], "source_id": f["source_id"],
                "dataset": f["dataset"], "category": f["category"], "family": f["family"],
                "function_name": f["function_name"], "signature": f["signature"],
                "start_line": f["start_line"], "end_line": f["end_line"],
                "canonical_model_input_sha256": f["canonical_model_input_sha256"],
                "content_sha256": f["content_sha256"],
                **d,
            })

    # Identical model inputs with different usable labels cannot be learned or scored.
    groups = defaultdict(list)
    for r in ledger:
        if r["status"] in USABLE:
            groups[r["canonical_model_input_sha256"]].append(r)
    conflict_groups = {h: rs for h, rs in groups.items() if len({r["label"] for r in rs}) > 1}
    for h, rs in conflict_groups.items():
        labels = dict(Counter(r["label"] for r in rs))
        for r in rs:
            r["pre_conflict"] = {"status": r["status"], "label": r["label"], "reason": r["reason"]}
            r.update(status="unresolved", label=None,
                     reason=f"input_label_conflict: identical model input carries labels {labels}")
    stats = {
        "spans": dict(span_stats),
        "input_label_conflict_groups": len(conflict_groups),
        "input_label_conflict_functions": sum(len(v) for v in conflict_groups.values()),
        "input_label_conflict_examples": [
            sorted({(r["function_name"], r["pre_conflict"]["label"], r["category"]) for r in rs})[:6]
            for rs in list(conflict_groups.values())[:10]],
    }
    return ledger, stats


def _manifest_label_origin(rec: dict, slither: dict) -> str:
    stem, fn = rec["contract_stem"], rec["function_name"]
    if stem.startswith("solidifi_") and rec["original_label"] == 0:
        return "name_regex"
    if stem in slither and fn in slither[stem]:
        return "slither"
    return "name_regex" if stem.startswith("solidifi_") else "curated_default_0"


def _disagreement_tab(rows: list[dict], tab) -> dict:
    return {
        "count": len(rows),
        "stored_vs_manifest": tab(rows, "stored_y", "manifest_label"),
        "outcome": tab(rows, "outcome"),
        "outcome_by_origin": tab(rows, "manifest_label_origin", "outcome"),
        "source_decision": tab(rows, "source_status", "source_label"),
        "stored_manifest_source": tab(rows, "stored_y", "manifest_label", "source_status",
                                      "source_label"),
        "by_parsed_category": tab([{**r, "cat": r["parsed_source"].split("/")[-2]} for r in rows],
                                  "cat", "outcome"),
    }


def historical_ledger(v2_rows: list[dict], v2_functions: list[dict]) -> tuple[list[dict], dict]:
    inv = json.loads((ROOT / "data/splits/fgat_v1/graph_inventory.json").read_text())["records"]
    slither_path = ROOT / "data" / "slither_annotations.json"
    slither = json.loads(slither_path.read_text()) if slither_path.is_file() else {}
    fn_by_key = {(f["path"], f["fn_index"]): f for f in v2_functions}
    row_by_id = {r["function_id"]: r for r in v2_rows}

    out = []
    for rec in inv:
        m = _FN_IDX_RE.search(Path(rec["graph_id"]).name)
        fn_idx = int(m.group(1)) if m else None
        parsed = fn_by_key.get((rec["source_path"], fn_idx))
        reproduced = parsed is not None and parsed["content_sha256"] == rec["content_sha256"]
        decision = row_by_id[parsed["function_id"]] if reproduced else None
        misattributed = rec["source_path"] != rec["nominal_source_path"]
        stored, manifest = rec["stored_y"], rec["label"]
        if decision is None:
            outcome = "unmatched"
        elif decision["status"] in ("out_of_task", "unresolved"):
            outcome = f"source_{decision['status']}"
        else:
            s = decision["label"]
            outcome = ("both_match_source" if stored == s == manifest else
                       "manifest_matches_source" if manifest == s else
                       "stored_matches_source" if stored == s else "neither_matches_source")
        out.append({
            "graph_id": rec["graph_id"],
            "contract_stem": rec["contract_stem"],
            "function_name": rec["function_name"],
            "claimed_source": rec["nominal_source_path"],
            "parsed_source": rec["source_path"],
            "misattributed": misattributed,
            "content_sha256": rec["content_sha256"],
            "stored_y": stored,
            "manifest_label": manifest,
            "manifest_label_origin": _manifest_label_origin(rec, slither),
            "contract_label": rec["original_label"],
            "v2_function_id": parsed["function_id"] if reproduced else None,
            "reproduced_by_v2_parse": reproduced,
            "source_status": decision["status"] if decision else None,
            "source_label": decision["label"] if decision else None,
            "source_reason": decision["reason"] if decision else None,
            "outcome": outcome,
            # A misattributed copy is superseded by the function in its claimed file.
            "decision": ("discard: misattributed parse copy; the claimed source is rebuilt in v2"
                         if misattributed else
                         f"superseded by v2 {parsed['function_id']}" if reproduced else
                         "quarantine: no reproducible v2 match"),
        })

    disagree = [r for r in out if r["stored_y"] != r["manifest_label"]]
    usable = [r for r in out if not r["misattributed"]]
    groups = defaultdict(list)
    for r in usable:
        groups[r["content_sha256"]].append(r)
    conflicts = [rs for rs in groups.values() if len({r["manifest_label"] for r in rs}) > 1]

    def tab(rows, *keys):
        return dict(sorted(Counter("|".join(str(r[k]) for k in keys) for r in rows).items()))

    conflict_detail = []
    for rs in sorted(conflicts, key=len, reverse=True):
        conflict_detail.append({
            "content_sha256": rs[0]["content_sha256"],
            "graphs": len(rs),
            "manifest_labels": dict(Counter(r["manifest_label"] for r in rs)),
            "by_function_label_origin": tab(rs, "function_name", "manifest_label",
                                            "manifest_label_origin"),
            "source_decisions": tab(rs, "source_status", "source_label"),
            "source_reasons": tab(rs, "source_reason"),
            "categories": dict(Counter(r["parsed_source"].split("/")[-2] for r in rs)),
            "families": len({r["parsed_source"].split("/")[-1] for r in rs}),
        })
    summary = {
        "historical_graphs": len(out),
        "reproduced_by_v2_parse": sum(r["reproduced_by_v2_parse"] for r in out),
        "reproduced_by_category": tab(out, "reproduced_by_v2_parse"),
        "misattributed": sum(r["misattributed"] for r in out),
        "outcome_all": tab(out, "outcome"),
        "outcome_usable": tab(usable, "outcome"),
        "manifest_label_origin": tab(out, "manifest_label_origin"),
        # Phase 2A's 3,888 are the usable graphs; misattributed copies are reported apart.
        "disagreements_usable": _disagreement_tab([r for r in disagree if not r["misattributed"]], tab),
        "disagreements_misattributed": _disagreement_tab([r for r in disagree if r["misattributed"]], tab),
        "conflict_groups": {"count": len(conflicts), "graphs": sum(map(len, conflicts)),
                            "groups": conflict_detail},
    }
    return out, summary


def main(v2: Path) -> dict:
    functions = json.loads((v2 / "functions.json").read_text())
    rows, v2_stats = v2_ledger(v2)
    hist, hist_summary = historical_ledger(rows, functions)
    summary = {
        "negative_class_definition": (
            "label 0 = the function's source range overlaps no injected BugLog span of its "
            "SolidiFI file (and contains none of the file category's injected identifiers), or "
            "contains no annotated line of its SmartBugs curated file. It means 'no known bug "
            "in the benchmark's own records', not 'verified secure'. Functions with a bug of a "
            "category outside {reentrancy, arithmetic, timestamp} are out_of_task, never 0."),
        "v2": {
            "functions": len(rows),
            "status": dict(Counter(r["status"] for r in rows)),
            "status_by_dataset": dict(Counter(f"{r['dataset']}|{r['status']}|{r['label']}"
                                              for r in rows)),
            "status_by_category": dict(sorted(Counter(
                f"{r['category']}|{r['status']}|{r['label']}" for r in rows).items())),
            "unresolved_reasons": dict(Counter(r["reason"].split(":")[0] for r in rows
                                               if r["status"] == "unresolved")),
            "out_of_task_reasons": dict(Counter(r["reason"] for r in rows
                                                if r["status"] == "out_of_task")),
            **v2_stats,
        },
        "historical": hist_summary,
    }
    for name, obj in (("label_ledger", rows), ("historical_label_ledger", hist),
                      ("label_summary", summary)):
        with open(v2 / f"{name}.json", "w") as f:
            json.dump(obj, f, indent=1)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", default="data/function_graphs_v2")
    s = main(ROOT / ap.parse_args().v2)
    print(json.dumps({k: v for k, v in s.items() if k != "negative_class_definition"},
                     indent=1)[:12000])
