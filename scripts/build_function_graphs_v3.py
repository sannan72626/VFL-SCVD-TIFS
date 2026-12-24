"""Rebuild the function-graph dataset as fgat-v3.0 from the source files (Phase 2E).

    env -u PURECHAIN_PRIVATE_KEY PYTHONPATH=<tree-sitter overlay> \
        .venv/bin/python -B scripts/build_function_graphs_v3.py --out data/function_graphs_v3

Every source comes from src.source_registry.enumerate_sources() and is parsed
from its own bytes with src/graph_v3.py; no v2 graph tensor is read. The v2
records (data/function_graphs_v2/functions.json) are read only to check that
each v3 function has the same identity (path, byte span, name, text hash) as
the v2 function the Phase 2D ledger describes. A function or source that does
not match, or does not parse, is recorded in failures.json; nothing is
substituted.

Labels: phase2d/label_ledger_v3.json supplies role, label_v3, caveats and
adjudication. The evidence behind each row is re-derived here from the source
(SolidiFI BugLog spans and markers, SmartBugs vulnerabilities.json and inline
annotations, via src.source_registry.label_function) and compared with the
ledger's v2 snapshot. supervised_label is set only for sink /
sink_interprocedural rows (label 1-3) and negatives (label 0) that are not
uncertain, whose evidence re-derives identically, and whose VF2-confirmed
model input carries no other supervised label. Every other row keeps its
provenance and has supervised_label = null with a reason. Rows whose label
depends on an unknown compiler version are withheld; their label under a
pre-0.8 compiler is kept separately for sensitivity counts only.

Output (refuses to overwrite):
  <out>/graphs/<dataset>/<category>/<file stem>/fn<index>.pt   (src/dataset_v3.py format)
  <out>/sources.json  functions.json  failures.json  label_ledger.json  build_info.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from importlib import metadata
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import dataset_v3 as D  # noqa: E402
from src import graph_v3 as G  # noqa: E402
from src.source_registry import (enumerate_sources, label_function, normalise_template,  # noqa: E402
                                 sha256_bytes, smartbugs_annotations, solidifi_injections)
from src.splits import UnionFind  # noqa: E402

V2 = ROOT / "data" / "function_graphs_v2"
LEDGER_V3 = ROOT / "phase2d" / "label_ledger_v3.json"
_PRAGMA_RE = re.compile(rb"pragma\s+solidity\s+([^;]+);")
SUPERVISED_ROLES = {"sink", "sink_interprocedural", "negative"}
WRAPPING = {"wrapping_pre_0_8", "ambiguous_version", "no_pragma"}
VALUE_CALLS = {"call_value", "call_plain", "send", "transfer_eth", "delegatecall", "call_option",
               "callcode"}
CODE = ("src/graph_v3.py", "src/dataset_v3.py", "src/source_registry.py", "src/splits.py",
        "scripts/build_function_graphs_v3.py")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def environment() -> dict:
    import numpy
    import tree_sitter
    import tree_sitter_solidity
    out = {"python": platform.python_version(), "executable": sys.executable,
           "platform": platform.platform(), "torch": torch.__version__,
           "numpy": numpy.__version__}
    for pkg in ("torch-geometric", "networkx"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    # tree-sitter comes from a read-only copy of the historical venv (no dist-info),
    # so its version is read from that venv and its binaries are hashed.
    hist = Path("/home/sannan/.venv/lib/python3.12/site-packages")
    for mod, dist in ((tree_sitter, "tree_sitter"), (tree_sitter_solidity, "tree_sitter_solidity")):
        info = sorted(hist.glob(f"{dist}-*.dist-info"))
        out[dist] = {"module_path": str(Path(mod.__file__).parent),
                     "historical_dist_info": info[0].name if info else None,
                     "binaries_sha256": {p.name: sha256_file(p)
                                         for p in sorted(Path(mod.__file__).parent.glob("*.so"))}}
    return out


def construct_counts(g: dict, ctx: G.FileContext, cname) -> dict:
    """Unknown, unresolved, truncated and unsupported constructs of one function graph."""
    kinds = Counter(n.kind for n in g["nodes"])
    roles = Counter(n.feats.get("role") for n in g["nodes"])
    calls = Counter(n.feats.get("call_kind") for n in g["nodes"])
    mods = Counter(n.feats.get("modifier") for n in g["nodes"])
    writes = Counter(w for n in g["nodes"] for w in n.feats.get("writes", ()))
    return {
        "unk_kind_nodes": kinds[G.UNK],
        "error_nodes": kinds[G.ERROR],
        "assembly_statements": kinds["assembly_statement"],
        "unresolved_identifiers": roles["unresolved"],
        "unresolved_calls": calls["unresolved_call"],
        "external_member_calls": calls["external_member_call"],
        "unresolved_modifiers": mods["unresolved"],
        "modifiers_by_name_only": mods["reentrancy_guard_name"] + mods["access_control_name"],
        "safemath_calls": sum(v for k, v in calls.items() if k and k.startswith("safemath_")),
        "unresolved_writes": writes["writes_unresolved"],
        "unresolved_base_contracts": int(ctx.has_unresolved_bases(cname)),
        "truncated": int(g["truncated"]),
        "has_error": int(g["has_error"]),
    }


def unlabelled_patterns(g: dict) -> list[str]:
    """Syntactic patterns of the task classes present in a function (caveats for negatives)."""
    out = []
    feats = [n.feats for n in g["nodes"]]
    if any(f.get("operator") in G.ARITH_OPS and f.get("arith") in WRAPPING for f in feats):
        out.append("unlabelled_arithmetic_under_wrapping_or_unknown_version")
    if any(f.get("builtin") in ("block.timestamp", "now") for f in feats):
        out.append("unlabelled_block_timestamp_use")
    if any(f.get("call_kind") in VALUE_CALLS for f in feats):
        out.append("unlabelled_low_level_or_value_call")
    return out


def build(out: Path, limit: int | None) -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists; versioned outputs are never overwritten")
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    v2 = {(f["path"], f["start_byte"], f["end_byte"]): f
          for f in json.loads((V2 / "functions.json").read_text())}
    v2_by_id = {f["function_id"]: f for f in v2.values()}
    ledger = {r["function_id"]: r for r in json.loads(LEDGER_V3.read_text())}
    out.mkdir(parents=True)

    sources, functions, failures, ledger_rows = [], [], [], []
    group_counts = Counter()
    edge_counts = Counter()
    refs = enumerate_sources()[:limit] if limit else enumerate_sources()
    matched_v2: set[str] = set()
    for ref in refs:
        raw = ref.abspath.read_bytes()
        m = _PRAGMA_RE.search(raw)
        src = {"dataset": ref.dataset, "category": ref.category, "path": ref.path,
               "family": ref.family, "source_id": ref.source_id,
               "source_sha256": sha256_bytes(raw), "bytes": len(raw),
               "lines": raw.count(b"\n") + 1,
               "pragma": m.group(1).decode(errors="replace").strip() if m else None,
               "has_import": b"import" in raw and bool(re.search(rb"^\s*import\s", raw, re.M))}
        try:
            ctx = G.FileContext(raw)
        except Exception as e:  # noqa: BLE001
            failures.append({"source_id": ref.source_id, "stage": "parse",
                             "reason": f"{type(e).__name__}: {e}"})
            sources.append({**src, "status": "parse_failed"})
            continue
        fns = G.function_nodes(ctx.tree.root_node)
        truth = solidifi_injections(ref) if ref.dataset == "solidifi" else smartbugs_annotations(ref)
        outside = ([] if ref.dataset == "solidifi" else
                   [a for a in truth if not any(f.start_point[0] + 1 <= a.line <= f.end_point[0] + 1
                                                for f in fns)])
        src.update(status="ok", tree_has_error=bool(ctx.tree.root_node.has_error),
                   version_context=ctx.version, uses_library_for=ctx.uses_library_for,
                   functions_found=len(fns), annotations_outside_functions=len(outside))
        kept = 0
        for i, fn in enumerate(fns):
            fid = f"{ref.source_id}#fn{i}"
            key = (ref.path, fn.start_byte, fn.end_byte)
            name_node = fn.child_by_field_name("name")
            # unnamed constructors / fallbacks are named as in v2 ("constructor", "fallback_receive")
            name = G._text(name_node) if name_node is not None else fn.type.removesuffix("_definition")
            text = raw[fn.start_byte:fn.end_byte]
            v2f = v2.get(key)
            identity = {"v2_function_id": v2f["function_id"] if v2f else None,
                        "same_id": bool(v2f) and v2f["function_id"] == fid,
                        "same_name": bool(v2f) and v2f["function_name"] == name,
                        "same_text_sha256": bool(v2f) and v2f["function_text_sha256"] == sha256_bytes(text),
                        "same_source_sha256": bool(v2f) and v2f["source_sha256"] == src["source_sha256"]}
            if not all(v for k, v in identity.items() if k != "v2_function_id"):
                failures.append({"function_id": fid, "source_id": ref.source_id, "stage": "identity",
                                 "reason": "no v2 function with the same id, span, name and text",
                                 "identity": identity})
                continue
            matched_v2.add(fid)
            try:
                g = G.build_function(ctx, fn)
                data = G.to_data(g)
            except Exception as e:  # noqa: BLE001
                failures.append({"function_id": fid, "source_id": ref.source_id, "stage": "build",
                                 "reason": f"{type(e).__name__}: {e}"})
                continue
            obj = D.pack(data)
            back = D.unpack(obj)
            mih = G.model_input_hash(data)
            if G.model_input_hash(back) != mih or not torch.equal(back.x, data.x):
                failures.append({"function_id": fid, "source_id": ref.source_id, "stage": "storage",
                                 "reason": "sparse round trip changed the model input"})
                continue
            stem = Path(ref.path).stem
            gpath = out / "graphs" / ref.dataset / ref.category / stem / f"fn{i}.pt"
            file_sha = D.save_graph(obj, gpath)
            cname, ckind = G._container_of(fn)
            cons = construct_counts(g, ctx, cname)
            for nd in g["nodes"]:
                for grp in ("operator", "role", "builtin", "call_kind", "arith", "modifier",
                            "version", "fn_kind", "literal"):
                    if nd.feats.get(grp) is not None:
                        group_counts[f"{grp}:{nd.feats[grp]}"] += 1
                for grp in ("writes", "admits", "flag"):
                    for v in nd.feats.get(grp, ()):
                        group_counts[f"{grp}:{v}"] += 1
            rel = Counter(data.edge_type.tolist())
            edge_counts.update({G.relation_name(r): c for r, c in rel.items()})
            functions.append({
                "function_id": fid, "source_id": ref.source_id, "path": ref.path, "fn_index": i,
                "dataset": ref.dataset, "category": ref.category, "family": ref.family,
                "source_sha256": src["source_sha256"], "function_name": name, "kind": fn.type,
                "contract": cname, "container_kind": ckind,
                "start_byte": fn.start_byte, "end_byte": fn.end_byte,
                "start_line": fn.start_point[0] + 1, "end_line": fn.end_point[0] + 1,
                "function_text_sha256": sha256_bytes(text),
                "function_text": sha256_bytes(normalise_template(
                    text.decode("utf-8", errors="replace")).encode())[:16],
                "num_nodes": int(data.num_nodes), "num_edges": int(data.edge_index.shape[1]),
                "edges_by_relation": {G.relation_name(r): c for r, c in sorted(rel.items())},
                "truncated": bool(g["truncated"]), "has_error": bool(g["has_error"]),
                "version_context": g["version"], "pragma": src["pragma"],
                "constructs": cons, "patterns": unlabelled_patterns(g),
                "graph_path": str(gpath.relative_to(ROOT)) if gpath.is_relative_to(ROOT) else str(gpath), "graph_file_sha256": file_sha,
                "exact_input_sha256": D.exact_input_hash(data),
                "model_input_sha256": mih,
                "typed_wl_sha256": D.typed_wl_hash(data),
                "v2_identity": identity,
            })
            # ---- evidence re-derived from the source, compared with the ledger snapshot
            lr = ledger.get(fid)
            d = label_function(ref, fn.start_point[0] + 1, fn.end_point[0] + 1,
                               text.decode("utf-8", errors="replace"), truth)
            if d["status"] == "negative" and outside:
                d = {**d, "status": "unresolved", "label": None,
                     "reason": "file has annotated lines outside every function"}
            ledger_rows.append({"function_id": fid, "ledger": lr, "rederived": d,
                                "patterns": functions[-1]["patterns"]})
            kept += 1
        src["functions_kept"] = kept
        sources.append(src)

    missing_v2 = sorted(set(v2_by_id) - matched_v2) if not limit else []
    for fid in missing_v2:
        failures.append({"function_id": fid, "stage": "identity",
                         "reason": "v2 function has no v3 function with the same span"})

    # ---- isomorphism classes: canonical inputs merged on a VF2 match inside typed-WL groups
    by_canon = {}
    for f in functions:
        by_canon.setdefault(f["model_input_sha256"], f)
    by_wl = defaultdict(set)
    for f in functions:
        by_wl[f["typed_wl_sha256"]].add(f["model_input_sha256"])
    uf = UnionFind(set(by_canon))
    vf2 = Counter()
    for canons in by_wl.values():
        canons = sorted(canons)
        if len(canons) < 2:
            continue
        graphs = {c: D.load_graph(ROOT / by_canon[c]["graph_path"], c) for c in canons}
        for a_i, a in enumerate(canons):
            for b in canons[a_i + 1:]:
                if uf.find(a) == uf.find(b):
                    continue
                iso = G.typed_isomorphic(graphs[a], graphs[b])
                vf2["isomorphic" if iso else "not_isomorphic"] += 1
                if iso:
                    uf.union(a, b)
    for f in functions:
        f["isomorphic_input"] = uf.find(f["model_input_sha256"])

    ledger_out = label_ledger(ledger_rows, {f["function_id"]: f for f in functions})

    def dump(name, obj, indent=1):
        with open(out / name, "w") as fh:
            json.dump(obj, fh, indent=indent, default=str)

    counts = {
        "sources": len(sources),
        "sources_by_status": dict(Counter(s["status"] for s in sources)),
        "sources_with_tree_errors": sum(bool(s.get("tree_has_error")) for s in sources),
        "functions_kept": len(functions),
        "v2_functions": len(v2_by_id),
        "v2_functions_without_v3_match": len(missing_v2),
        "failures_by_stage": dict(Counter(f["stage"] for f in failures)),
        "functions_truncated": sum(f["truncated"] for f in functions),
        "functions_with_tree_errors": sum(f["has_error"] for f in functions),
        "functions_by_dataset_category": dict(Counter(f"{f['dataset']}/{f['category']}"
                                                      for f in functions)),
        "distinct_exact_inputs": len({f["exact_input_sha256"] for f in functions}),
        "distinct_model_inputs": len(by_canon),
        "distinct_isomorphic_inputs": len({f["isomorphic_input"] for f in functions}),
        "distinct_typed_wl": len(by_wl),
        "vf2_checks": dict(vf2),
        "nodes": {"total": sum(f["num_nodes"] for f in functions),
                  "max": max((f["num_nodes"] for f in functions), default=0)},
        "edges_by_relation": dict(sorted(edge_counts.items())),
        "feature_values_by_node": dict(sorted(group_counts.items())),
    }
    info = {
        "dataset_version": "function_graphs_v3",
        "representation": G.REPRESENTATION_VERSION, **D.describe_storage(),
        "max_nodes": G.MAX_NODES, "min_fn_nodes": None,
        "stored_y": -1, "labels": "label_ledger.json (supervised_label)",
        "started_utc": started, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": "python " + " ".join([str(Path(sys.argv[0]))] + sys.argv[1:]),
        "environment": environment(),
        "parser_backend": "tree_sitter_solidity",
        "compiler": "none: graphs come from a tree-sitter syntax parse; solc is not invoked",
        "code_sha256": {c: sha256_file(ROOT / c) for c in CODE},
        "inputs_sha256": {"data/function_graphs_v2/functions.json": sha256_file(V2 / "functions.json"),
                          "phase2d/label_ledger_v3.json": sha256_file(LEDGER_V3)},
        "vocabulary_problems": G.vocabulary_problems(),
        "feature_layout_sha256": hashlib.sha256(json.dumps(G.feature_layout(), sort_keys=True)
                                                .encode()).hexdigest(),
        "counts": counts,
        "label_summary": ledger_out["summary"],
    }
    dump("sources.json", sources)
    dump("functions.json", functions)
    dump("failures.json", failures)
    dump("label_ledger.json", ledger_out["rows"])
    dump("build_info.json", info)
    return info


def label_ledger(rows: list[dict], fns: dict) -> dict:
    out = []
    for r in rows:
        lr, d = r["ledger"], r["rederived"]
        f = fns[r["function_id"]]
        if lr is None:
            out.append({"function_id": r["function_id"], "role": None, "label_v3": None,
                        "supervised_label": None, "withheld_reason": "not_in_phase2d_ledger",
                        "rederived": d})
            continue
        v2 = lr["v2"]
        evidence_agrees = (d["status"] == v2["status"] and d["label"] == v2["label"]
                           and sorted(d.get("templates", [])) == sorted(v2.get("templates", [])))
        caveats = list(lr["caveats"])
        version_dependent = "requires_compiler_version" in caveats
        if lr["role"] == "negative":
            caveats += ["no_known_bug_not_verified_secure"] + [
                p for p in r["patterns"] if p not in caveats]
        if not evidence_agrees:
            sup, why = None, "evidence_rederivation_mismatch"
        elif lr["role"] not in SUPERVISED_ROLES:
            sup, why = None, f"withheld_role:{lr['role']}"
        elif version_dependent:
            sup, why = None, "requires_compiler_version"
        elif lr["uncertain"]:
            sup, why = None, "uncertain"
        elif lr["label_v3"] is None:
            sup, why = None, "no_label_v3"
        else:
            sup, why = lr["label_v3"], None
        out.append({
            "function_id": r["function_id"], "source_id": lr["source_id"],
            "dataset": lr["dataset"], "category": lr["category"], "family": lr["family"],
            "function_name": lr["function_name"], "role": lr["role"],
            "task_class": lr["task_class"], "label_v3": lr["label_v3"],
            "supervised_label": sup, "withheld_reason": why,
            "label_if_compiled_pre_0_8": lr["label_v3"] if version_dependent else None,
            "uncertain": lr["uncertain"], "caveats": caveats,
            "templates": v2.get("templates", []),
            "evidence": {k: v for k, v in d.items() if k not in ("status", "label", "reason",
                                                                  "templates")},
            "evidence_status": d["status"], "evidence_reason": d["reason"],
            "evidence_agrees_with_ledger": evidence_agrees,
            "adjudication": lr["adjudication"],
            "version_context": f["version_context"], "pragma": f["pragma"],
            "truncated": f["truncated"],
        })
    # identical (VF2-confirmed) model inputs carrying different supervised labels
    groups = defaultdict(list)
    for o in out:
        if o["supervised_label"] is not None:
            groups[fns[o["function_id"]]["isomorphic_input"]].append(o)
    conflicts = {k: v for k, v in groups.items() if len({o["supervised_label"] for o in v}) > 1}
    for v in conflicts.values():
        labels = dict(Counter(o["supervised_label"] for o in v))
        for o in v:
            o["pre_conflict_supervised_label"] = o["supervised_label"]
            o["supervised_label"] = None
            o["withheld_reason"] = f"input_label_conflict:{labels}"
    sup = [o for o in out if o["supervised_label"] is not None]
    summary = {
        "rows": len(out),
        "supervised_by_label": dict(sorted(Counter(o["supervised_label"] for o in sup).items())),
        "withheld_by_reason": dict(Counter(o["withheld_reason"].split(":{")[0]
                                           for o in out if o["supervised_label"] is None)),
        "evidence_mismatches": sum(not o.get("evidence_agrees_with_ledger", True) for o in out),
        "input_label_conflict_groups": len(conflicts),
        "requires_compiler_version": dict(Counter(
            f"{o['role']}|label_if_pre_0_8={o['label_if_compiled_pre_0_8']}"
            for o in out if "requires_compiler_version" in o.get("caveats", []))),
    }
    return {"rows": out, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/function_graphs_v3")
    ap.add_argument("--limit", type=int, default=None, help="first N sources (dry runs only)")
    args = ap.parse_args()
    info = build(ROOT / args.out, args.limit)
    print(json.dumps({k: v for k, v in info["counts"].items()
                      if k != "feature_values_by_node"}, indent=1))
    print(json.dumps(info["label_summary"], indent=1))


if __name__ == "__main__":
    main()
