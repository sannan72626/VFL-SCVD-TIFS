"""Function-level label granularity for the v3 ledger (Phase 2D).

    env -u PURECHAIN_PRIVATE_KEY PYTHONPATH=<tree-sitter overlay> \
        .venv/bin/python -B scripts/phase2d_label_granularity.py

Reads data/function_graphs_v2/{functions,label_ledger}.json (unchanged) and the
hand adjudication in phase2d/configs/label_granularity.yaml. Writes
phase2d/label_ledger_v3.json and phase2d/label_granularity_summary.json
(refuses to overwrite either).

Roles come only from benchmark provenance (SolidiFI template membership,
SmartBugs annotated lines) and the hand table. A syntactic cross-check on the
v3 graph (does a sink contain an operation of its class?) can only add the
caveat ``sanity_check_mismatch`` and mark a row uncertain; it never changes a
role or a label. Slither output is not read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import graph_v3 as G  # noqa: E402

V2 = ROOT / "data" / "function_graphs_v2"
CONFIG = ROOT / "phase2d" / "configs" / "label_granularity.yaml"
IN_TASK = {("solidifi", "Re-entrancy"): 1, ("solidifi", "Overflow-Underflow"): 2,
           ("solidifi", "Timestamp-Dependency"): 3, ("smartbugs_curated", "reentrancy"): 1,
           ("smartbugs_curated", "arithmetic"): 2, ("smartbugs_curated", "time_manipulation"): 3}
NAME_SUFFIX = re.compile(r"_(intou|ovrflow|undrflow|re_ent|tmstmp)\d+$")
ROLE_RANK = ["sink", "sink_interprocedural", "span_member", "supporting_member", "context_uncertain"]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def name_pattern(fn_name: str) -> str:
    m = NAME_SUFFIX.search(fn_name)
    return fn_name[:m.start()] + "_" + m.group(1) if m else fn_name


def solidifi_role(row: dict, rules: list[dict]) -> dict:
    pat = name_pattern(row["function_name"])
    hits = []
    for t in row["templates"]:
        match = [r for r in rules if r["name"] == pat and t in r["templates"]]
        if len(match) != 1:
            raise SystemExit(f"{row['function_id']}: template {t} / {pat}: {len(match)} rules")
        hits.append(match[0])
    best = min(hits, key=lambda r: ROLE_RANK.index(r["role"]))
    return {"role": best["role"], "caveats": sorted({c for h in hits for c in h.get("caveats", [])}),
            "rationale": best["rationale"],
            "rule": {"name_pattern": pat, "templates": row["templates"]}}


def syntactic_evidence(graph: dict) -> dict:
    """Which operation classes occur in the v3 graph (cross-check only)."""
    ev = Counter()
    for n in graph["nodes"]:
        f = n.feats
        if f.get("operator") in G.ARITH_OPS and f.get("arith"):
            ev["arithmetic_op"] += 1
        if str(f.get("call_kind", "")).startswith("safemath_"):
            ev["safemath_call"] += 1
        if f.get("call_kind") in ("call_value", "call_plain", "delegatecall", "callcode", "send",
                                  "transfer_eth", "external_member_call", "contract_cast"):
            ev["external_call"] += 1
        if f.get("builtin") in ("block.timestamp", "now"):
            ev["timestamp_read"] += 1
        if f.get("modifier") is not None:
            ev["modifier_invocation"] += 1
    return dict(ev)


def consistent(label: int, role: str, ev: dict) -> bool:
    has = {1: ev.get("external_call", 0) > 0,
           2: ev.get("arithmetic_op", 0) + ev.get("safemath_call", 0) > 0,
           3: ev.get("timestamp_read", 0) > 0}[label]
    if role == "sink":
        return has
    if role == "span_member":
        return not has
    return True             # sink_interprocedural: the operation is elsewhere by definition


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="phase2d/label_ledger_v3.json")
    ap.add_argument("--summary", default="phase2d/label_granularity_summary.json")
    args = ap.parse_args()
    out, summ = ROOT / args.out, ROOT / args.summary
    for p in (out, summ):
        if p.exists():
            sys.exit(f"{p} exists; refusing to overwrite")
    cfg = yaml.safe_load(CONFIG.read_text())
    functions = {f["function_id"]: f for f in json.loads((V2 / "functions.json").read_text())}
    ledger = json.loads((V2 / "label_ledger.json").read_text())
    overrides = cfg["smartbugs"]["overrides"]
    unannotated = cfg["smartbugs"]["unannotated"]
    used_overrides, used_unannotated = set(), set()

    # v3 graphs for in-task rows of in-task files (cross-check + version context)
    graphs, versions = {}, {}
    by_path = defaultdict(list)
    for r in ledger:
        if (r["dataset"], r["category"]) in IN_TASK and r["status"] in ("positive", "negative"):
            by_path[functions[r["function_id"]]["path"]].append(r["function_id"])
    for path, fids in by_path.items():
        ctx = G.FileContext((ROOT / path).read_bytes())
        nodes = {(n.start_byte, n.end_byte): n for n in G.function_nodes(ctx.tree.root_node)}
        for fid in fids:
            f = functions[fid]
            graphs[fid] = G.build_function(ctx, nodes[(f["start_byte"], f["end_byte"])])
            versions[fid] = ctx.version

    rows = []
    for r in ledger:
        fid, key = r["function_id"], (r["dataset"], r["category"])
        task = IN_TASK.get(key)
        v2 = {k: r[k] for k in ("status", "label", "reason", "templates", "injections",
                                "annotations", "function_has_marker") if k in r}
        row = {"function_id": fid, "source_id": r["source_id"], "dataset": r["dataset"],
               "category": r["category"], "family": r["family"],
               "function_name": r["function_name"], "v2": v2,
               "role": None, "task_class": task, "label_v3": None, "caveats": [],
               "uncertain": False, "adjudication": None}
        if r["status"] in ("out_of_task", "unresolved"):
            row["role"] = r["status"]
            row["adjudication"] = {"source": "v2 status", "rationale": r["reason"]}
        elif r["status"] == "positive":
            if r["dataset"] == "solidifi":
                a = solidifi_role(r, cfg["solidifi"][r["category"]])
                row.update(role=a["role"], caveats=a["caveats"])
                row["adjudication"] = {"source": "solidifi template table", **a["rule"],
                                       "rationale": a["rationale"]}
            else:
                f = functions[fid]
                lines = sorted({x["line"] for x in r["annotations"]})
                if not all(f["start_line"] <= ln <= f["end_line"] for ln in lines):
                    sys.exit(f"{fid}: annotation outside function span")
                o = overrides.get(fid)
                if o:
                    used_overrides.add(fid)
                    row.update(role=o["role"], caveats=list(o.get("caveats", [])))
                    rat = o["rationale"]
                else:
                    row["role"] = "sink"
                    rat = f"annotated line(s) {lines} inside the function"
                row["adjudication"] = {"source": "smartbugs annotation", "annotated_lines": lines,
                                       "rationale": rat}
        else:                                                   # v2 negative
            u = unannotated.get(fid)
            if u:
                used_unannotated.add(fid)
                row["role"] = u["role"]
                row["adjudication"] = {"source": "smartbugs unannotated table",
                                       "supports": u.get("for"), "rationale": u["rationale"]}
            else:
                row["role"] = "negative"
                row["adjudication"] = {"source": "v2 status", "rationale": r["reason"]}
        if row["role"] in cfg["clean_training_roles"]:
            row["label_v3"] = r["label"]
        elif row["role"] in cfg["clean_negative_roles"]:
            row["label_v3"] = 0
        if fid in graphs and task is not None:
            ev = syntactic_evidence(graphs[fid])
            row["syntactic_cross_check"] = ev
            if r["status"] == "positive" and not consistent(task, row["role"], ev):
                row["caveats"] = sorted(set(row["caveats"]) | {"sanity_check_mismatch"})
                row["uncertain"] = True
            if task == 2 and r["status"] == "positive" and versions[fid]["admits_0_8_plus"]:
                row["caveats"] = sorted(set(row["caveats"]) | {"requires_compiler_version"})
                row["uncertain"] = True
        if row["role"] in ("context_uncertain", "unresolved"):
            row["uncertain"] = True
        rows.append(row)

    missing = (set(overrides) - used_overrides) | (set(unannotated) - used_unannotated)
    if missing:
        sys.exit(f"adjudication entries matched no ledger row: {sorted(missing)}")

    def tab(pred):
        c = defaultdict(Counter)
        for x in rows:
            if pred(x):
                c[f"{x['dataset']}/{x['category']}"][x["role"]] += 1
        return {k: dict(v) for k, v in sorted(c.items())}

    in_task = lambda x: x["task_class"] is not None  # noqa: E731
    caveats = defaultdict(Counter)
    for x in rows:
        for c in x["caveats"]:
            caveats[f"{x['dataset']}/{x['category']}/{x['role']}"][c] += 1
    v2_pos = [x for x in rows if x["v2"]["status"] == "positive" and in_task(x)]
    summary = {
        "status": "exploratory; hand adjudication, not ground truth beyond benchmark provenance",
        "inputs_sha256": {"functions.json": sha256_file(V2 / "functions.json"),
                          "label_ledger.json": sha256_file(V2 / "label_ledger.json"),
                          "label_granularity.yaml": sha256_file(CONFIG)},
        "roles_in_task": tab(in_task),
        "v2_positives": len(v2_pos),
        "v2_positives_by_v3_role": dict(Counter(x["role"] for x in v2_pos)),
        "v2_negatives_reassigned": {x["function_id"]: x["role"] for x in rows
                                    if x["v2"]["status"] == "negative" and x["role"] != "negative"},
        "arithmetic_span_members": {
            "count": sum(x["role"] == "span_member" and x["task_class"] == 2 for x in rows),
            "by_name_pattern": dict(Counter(x["adjudication"]["name_pattern"] for x in rows
                                            if x["role"] == "span_member")),
        },
        "caveats": {k: dict(v) for k, v in sorted(caveats.items())},
        "uncertain_rows_in_task": sum(x["uncertain"] for x in rows if in_task(x)),
        "sanity_check_mismatches": [
            {"function_id": x["function_id"], "role": x["role"], "evidence": x["syntactic_cross_check"]}
            for x in rows if "sanity_check_mismatch" in x["caveats"]],
        "clean_label_counts_v3": dict(Counter(
            x["label_v3"] for x in rows if x["label_v3"] is not None and in_task(x))),
        "clean_label_counts_v2_positive_or_negative": dict(Counter(
            x["v2"]["label"] for x in rows if x["v2"]["status"] in ("positive", "negative") and in_task(x))),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    summ.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "sanity_check_mismatches"}, indent=1))
    print("sanity mismatches:", len(summary["sanity_check_mismatches"]))
    for m in summary["sanity_check_mismatches"][:20]:
        print(" ", m)


if __name__ == "__main__":
    main()
