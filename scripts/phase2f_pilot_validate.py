"""Validate the Phase 2F Web3Bugs pilot with the frozen v3 parser; check overlap with v3.

    PYTHONPATH=<tree-sitter overlay> env -u PURECHAIN_PRIVATE_KEY \
        .venv/bin/python -B scripts/phase2f_pilot_validate.py --scratch <dir outside the repo>

Reads the read-only raw store data/external_raw/web3bugs/<commit>/ (contract
files listed in its PROVENANCE.json) and data/function_graphs_v3/. Nothing is
written into either; v3 manifests and graphs are only read. Downloaded code is
never executed: the .sol files are parsed by tree-sitter and, for a syntax
check only, by the locally installed pinned solc (~/.solcx), which reads them
as data. solc releases older than --stop-after support are given an
import-stripped copy written under --scratch, and only ParserError counts.

Writes phase2f/pilot_validation/{files,functions,dedup,summary}.json and
refuses to overwrite them. No graph tensor is saved and no model is run.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import dataset_v3 as D  # noqa: E402
from src import graph_v3 as G  # noqa: E402
from src import splits as S  # noqa: E402
from src.source_registry import normalise_template  # noqa: E402

_spec = importlib.util.spec_from_file_location("build_v3", ROOT / "scripts/build_function_graphs_v3.py")
B3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B3)

COMMIT = "fd8544e84f0d6cea4b4d6a44ee62d8f7623648f4"
STORE = ROOT / "data" / "external_raw" / "web3bugs" / COMMIT
V3 = ROOT / "data" / "function_graphs_v3"
OUT = ROOT / "phase2f" / "pilot_validation"
SOLCX = Path.home() / ".solcx"

# Contest -> (compiler the project's own build would use, evidence, status).
# "pinned": exact pragma or a single configured compiler; "inferred": the tool's
# selection rule applied to the configured/installed versions, not observed;
# "unresolved": no build configuration in the snapshot.
RESOLVED_SOLC = {
    "8": ("0.6.8", "pragma 0.6.8; hardhat.config.js solidity.version 0.6.8", "pinned"),
    "14": ("0.6.12", "pragma 0.6.12 (exact); no build config in the contest snapshot", "pinned"),
    "17": ("0.6.12", "pragma >=0.6.0 <0.7.0; hardhat.config.js lists 0.6.8 and 0.6.12; Hardhat "
                     "uses the newest configured compiler that satisfies the pragma", "inferred"),
    "23": ("0.7.6", "pragma ^0.7.0; brownie-config.yaml pins no solc version (Brownie picks the "
                    "newest 0.7.x available); remapping openzeppelin-contracts@3.4.0-solc-0.7",
           "inferred"),
    "29": ("0.8.7", "pragma >=0.8.0; hardhat.config.ts compilers 0.8.7/0.6.12/0.4.19", "pinned"),
    "35": ("0.8.7", "pragma >=0.8.0; hardhat.config.ts compilers 0.8.7/0.6.12/0.4.19", "pinned"),
    "42": ("0.8.7", "pragma ^0.8.0; hardhat.config.ts version 0.8.7", "pinned"),
    "49": ("0.8.7", "pragma ^0.8.7; brownie-config.yaml solc.version 0.8.7", "pinned"),
    "75": ("0.8.10", "pragma =0.8.10; hardhat.config.js version 0.8.10", "pinned"),
    "90": (None, "pragma >=0.8.7; no build config in the contest snapshot", "unresolved"),
    "97": ("0.8.0", "pragma 0.8.0 (exact); hardhat.config.ts compilers 0.8.0/0.8.2", "pinned"),
    "104": ("0.8.4", "pragma ^0.8.0; hardhat.config.js version 0.8.4", "pinned"),
    "106": ("0.8.12", "pragma 0.8.12; hardhat.config.js version 0.8.12", "pinned"),
    "107": ("0.8.0", "pragma ^0.8.0; hardhat.config.ts version 0.8.0", "pinned"),
    "145": ("0.8.13", "pragma ^0.8.4; hardhat.config.ts version 0.8.13", "pinned"),
    "192": ("0.8.17", "pragma ^0.8.0; hardhat.config.js versions 0.8.17", "pinned"),
    "193": ("0.8.17", "pragma ^0.8.17; foundry.toml solc 0.8.17", "pinned"),
}
PARSE_CHECK_FALLBACK = {"90": "0.8.7"}       # lowest release admitted by the pragma

IMPORT_RE = re.compile(rb"^\s*import\b[^;]*;", re.M | re.S)
IMPORT_PATH_RE = re.compile(rb"[\"']([^\"']+)[\"']")
INJECTION_SUFFIX_RE = re.compile(r"_(intou|ovrflow|re_ent|tmstmp|unchk|txorigin|TOD)\d+")
SB_ANNOTATION_RE = re.compile(r"<yes>\s*<report>", re.I)
CONSTRUCT_TYPES = ("unchecked", "try_statement", "revert_statement", "error_declaration",
                   "user_defined_type_definition", "override_specifier", "virtual",
                   "immutable", "using_directive", "assembly_statement", "import_directive",
                   "fallback_receive_definition", "emit_statement", "modifier_definition")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def contract_files() -> list[dict]:
    prov = json.loads((STORE / "PROVENANCE.json").read_text())
    return [r for r in prov["files"] if r["kind"] == "contract_source"]


def tree_constructs(root) -> dict:
    c, free_fns, stack = Counter(), 0, [root]
    while stack:
        n = stack.pop()
        if n.type in CONSTRUCT_TYPES:
            c[n.type] += 1
        if n.type == "function_definition" and n.parent is not None and n.parent.type == "source_file":
            free_fns += 1
        stack.extend(n.children)
    return {**{k: c[k] for k in CONSTRUCT_TYPES}, "free_functions": free_fns}


def version_tuple(v: str) -> tuple:
    return tuple(int(x) for x in v.split("."))


def solc_binary(version: str) -> Path:
    return SOLCX / f"solc-v{version}"


def solc_parse_check(path: Path, version: str, scratch: Path) -> dict:
    exe = solc_binary(version)
    if not exe.exists():
        return {"solc": version, "status": "solc_not_installed"}
    help_text = subprocess.run([str(exe), "--help"], capture_output=True, text=True).stdout
    if "--stop-after" in help_text:
        cmd, mode = [str(exe), "--stop-after", "parsing", str(path)], "stop_after_parsing"
    else:
        raw = path.read_bytes()
        stripped = IMPORT_RE.sub(lambda m: re.sub(rb"[^\n]", b" ", m.group(0)), raw)
        tmp = scratch / "solc_stripped" / path.relative_to(STORE)
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(stripped)
        cmd, mode = [str(exe), str(tmp)], "full_compile_imports_stripped"
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=scratch, timeout=120)
    kinds = Counter(re.findall(r"^(\w+Error|Error)\b", p.stderr, re.M))
    parser_errors = kinds.get("ParserError", 0)
    return {"solc": version, "mode": mode, "returncode": p.returncode,
            "error_kinds": dict(kinds), "parser_errors": parser_errors,
            "syntax_accepted": parser_errors == 0 and (mode == "full_compile_imports_stripped"
                                                       or p.returncode == 0),
            "stderr_head": p.stderr[:400]}


def edge_feature_integrity(data) -> dict:
    n, E = data.num_nodes, len(G.EDGE_TYPES)
    ei, et, x = data.edge_index, data.edge_type, data.x.numpy()
    fwd = Counter((int(a), int(b), int(r)) for a, b, r in zip(ei[0], ei[1], et) if r < E)
    rev = Counter((int(b), int(a), int(r) - E) for a, b, r in zip(ei[0], ei[1], et) if r >= E)
    one_hot = {}
    for grp in ("kind", "field", "ordinal"):
        lay = G.feature_layout()[grp]
        sub = x[:, lay["offset"]:lay["offset"] + len(lay["values"])]
        one_hot[grp] = bool((sub.sum(1) == 1).all())
    return {"x_shape_ok": tuple(x.shape) == (n, G.FEATURE_DIM),
            "x_finite_in_0_1": bool(np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1),
            "one_hot_exact": one_hot,
            "edge_index_in_range": bool(ei.numel() == 0 or (ei.min() >= 0 and ei.max() < n)),
            "edge_type_in_range": bool(et.numel() == 0 or (et.min() >= 0 and et.max() < G.NUM_RELATIONS)),
            "reverse_edges_paired": fwd == rev}


def annotate(source: bytes, fns) -> bytes:
    """Insert SmartBugs-style and audit-style comments before and inside each function."""
    lines = source.split(b"\n")
    starts = {fn.start_point[0] for fn in fns}
    out = []
    for i, line in enumerate(lines):
        if i in starts:
            out.append(b"// <yes> <report> REENTRANCY  /* @audit-issue injected annotation */")
        out.append(line + (b" // @audit note" if i in starts and not line.rstrip().endswith(b"\\") else b""))
    return b"\n".join(out)


def build_hashes(source: bytes) -> list[str]:
    ctx = G.FileContext(source)
    return [G.model_input_hash(G.to_data(G.build_function(ctx, fn)))
            for fn in G.function_nodes(ctx.tree.root_node)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True, type=Path)
    args = ap.parse_args()
    scratch = args.scratch.resolve()
    if ROOT in scratch.parents or scratch == ROOT:
        sys.exit("--scratch must be outside the repository")
    if OUT.exists():
        sys.exit(f"{OUT} exists; versioned outputs are never overwritten")
    scratch.mkdir(parents=True, exist_ok=True)

    files_out, functions = [], []
    for rec in contract_files():
        path = STORE / rec["path"]
        raw = path.read_bytes()
        if sha256(raw) != rec["sha256"]:
            sys.exit(f"{rec['path']}: sha256 differs from PROVENANCE.json")
        contest = rec["path"].split("/")[1]
        pin, pin_evidence, pin_status = RESOLVED_SOLC[contest]
        ctx = G.FileContext(raw)
        root = ctx.tree.root_node
        rng = G.pragma_range(root)
        pin_in_pragma = (None if pin is None or rng is None else
                         rng[0] <= version_tuple(pin) < rng[1])
        pin_arith = None if pin is None else ("checked_0_8" if version_tuple(pin) >= (0, 8, 0)
                                              else "wrapping_pre_0_8")
        fns = G.function_nodes(root)
        imports = [m.decode() for imp in IMPORT_RE.findall(raw) for m in IMPORT_PATH_RE.findall(imp)[:1]]
        source_id = f"web3bugs@{COMMIT[:12]}/{rec['path']}"

        blanked = G.blank_comments(raw)
        h_orig = build_hashes(raw)
        h_blank = build_hashes(blanked)
        h_annot = build_hashes(annotate(raw, fns))
        ctx_b = G.FileContext(blanked)
        spans_b = [(f.start_byte, f.end_byte) for f in G.function_nodes(ctx_b.tree.root_node)]

        check_version = pin or PARSE_CHECK_FALLBACK[contest]
        files_out.append({
            "source_id": source_id, "path": rec["path"], "contest": contest,
            "source_sha256": rec["sha256"], "spdx": rec["licence"], "pragma": rec["pragma"],
            "pragma_range": [list(rng[0]), list(rng[1])] if rng else None,
            "v3_version_context": ctx.version,
            "resolved_solc": pin, "resolved_solc_status": pin_status,
            "resolved_solc_evidence": pin_evidence,
            "resolved_solc_satisfies_pragma": pin_in_pragma,
            "resolved_solc_arith": pin_arith,
            "v3_arith_agrees_with_resolved_solc": None if pin_arith is None else ctx.version["arith"] == pin_arith,
            "solc_parse_check": solc_parse_check(path, check_version, scratch),
            "tree_has_error": bool(root.has_error),
            "imports": imports, "imports_resolvable_in_store": sum(
                (path.parent / i).resolve().is_relative_to(STORE) and (path.parent / i).resolve().exists()
                for i in imports),
            "constructs": tree_constructs(root),
            "functions_found": len(fns),
            "comment_invariance": {"functions": len(h_orig), "same_function_count": len(h_blank) == len(h_orig),
                                   "same_spans": spans_b == [(f.start_byte, f.end_byte) for f in fns],
                                   "hash_changed": sum(a != b for a, b in zip(h_orig, h_blank))},
            "annotation_invariance": {"same_function_count": len(h_annot) == len(h_orig),
                                      "hash_changed": sum(a != b for a, b in zip(h_orig, h_annot))},
            "solidifi_injection_suffixes": len(INJECTION_SUFFIX_RE.findall(raw.decode("utf-8", "replace"))),
            "smartbugs_annotations": len(SB_ANNOTATION_RE.findall(raw.decode("utf-8", "replace"))),
            "normalised_lines": None,   # filled below (kept out of the JSON)
        })
        files_out[-1]["normalised_lines"] = set(S.normalised_lines(raw.decode("utf-8", "replace")))

        for i, fn in enumerate(fns):
            name_node = fn.child_by_field_name("name")
            name = G._text(name_node) if name_node is not None else fn.type.removesuffix("_definition")
            text = raw[fn.start_byte:fn.end_byte]
            cname, ckind = G._container_of(fn)
            rec_fn = {"function_id": f"{source_id}#fn{i}", "source_id": source_id, "path": rec["path"],
                      "contest": contest, "fn_index": i, "function_name": name, "kind": fn.type,
                      "contract": cname, "container_kind": ckind,
                      "start_byte": fn.start_byte, "end_byte": fn.end_byte,
                      "start_line": fn.start_point[0] + 1, "end_line": fn.end_point[0] + 1,
                      "function_text_sha256": sha256(text),
                      "function_text": sha256(normalise_template(
                          text.decode("utf-8", errors="replace")).encode())[:16]}
            try:
                g = G.build_function(ctx, fn)
                data = G.to_data(g)
            except Exception as e:  # noqa: BLE001
                functions.append({**rec_fn, "build_error": f"{type(e).__name__}: {e}"})
                continue
            back = D.unpack(D.pack(data))
            arith = Counter(n.feats.get("arith") for n in g["nodes"]
                            if n.feats.get("operator") in G.ARITH_OPS)
            unk = Counter(n.kind for n in g["nodes"] if n.kind not in G.KINDS)
            rel = Counter(data.edge_type.tolist())
            functions.append({
                **rec_fn, "build_error": None,
                "num_nodes": int(data.num_nodes), "num_edges": int(data.edge_index.shape[1]),
                "truncated": bool(g["truncated"]), "has_error": bool(g["has_error"]),
                "version_context": g["version"],
                "edges_by_relation": {G.relation_name(r): c for r, c in sorted(rel.items())},
                "arith_semantics_of_operators": {str(k): v for k, v in sorted(arith.items(), key=str)},
                "unknown_kinds": dict(unk),
                "constructs": B3.construct_counts(g, ctx, cname),
                "patterns": B3.unlabelled_patterns(g),
                "integrity": edge_feature_integrity(data),
                "pack_round_trip": G.model_input_hash(back) == G.model_input_hash(data)
                                   and torch.equal(back.x, data.x),
                "exact_input_sha256": D.exact_input_hash(data),
                "model_input_sha256": G.model_input_hash(data),
                "typed_wl_sha256": D.typed_wl_hash(data),
                "_wl_set": D.wl_label_set(data),
            })

    # ---------------------------------------------------------------- overlap with v3
    v3_fns = json.loads((V3 / "functions.json").read_text())
    v3_src = json.loads((V3 / "sources.json").read_text())
    by_key = {k: defaultdict(list) for k in ("source_sha256", "function_text_sha256", "function_text",
                                             "exact_input_sha256", "model_input_sha256", "typed_wl_sha256")}
    for f in v3_fns:
        for k in by_key:
            by_key[k][f[k]].append(f["function_id"])
    v3_sources = {s["source_sha256"] for s in v3_src}
    v3_lines = {s["source_id"]: set(S.normalised_lines((ROOT / s["path"]).read_text(errors="replace")))
                for s in v3_src}

    file_overlap = []
    for fo in files_out:
        best = max(((S.jaccard(fo["normalised_lines"], ln), sid) for sid, ln in v3_lines.items()),
                   default=(0.0, None))
        file_overlap.append({"source_id": fo["source_id"], "source_sha256_in_v3": fo["source_sha256"] in v3_sources,
                             "max_clone_jaccard_vs_v3": round(best[0], 4), "nearest_v3_source": best[1],
                             "clone_family_merge_with_v3": best[0] >= S.CLONE_JACCARD})
    # pilot-internal clone families (same threshold as v2/v3)
    fam_map, fam_edges = S.merge_clone_families({fo["source_id"]: fo["normalised_lines"] for fo in files_out})

    fn_overlap = []
    for f in functions:
        if f.get("build_error"):
            continue
        hits = {k: len(by_key[k].get(f[k], [])) for k in by_key if k != "source_sha256"}
        fn_overlap.append({"function_id": f["function_id"], **{f"v3_{k}_matches": v for k, v in hits.items()}})

    # nearest v3 function by typed-WL label-set Jaccard (all 19,783 v3 inputs, one per isomorphic input)
    reps = {}
    for f in v3_fns:
        reps.setdefault(f["isomorphic_input"], f)
    v3_sets = {iso: D.wl_label_set(D.load_graph(ROOT / r["graph_path"], r["model_input_sha256"]))
               for iso, r in reps.items()}
    for row, f in zip(fn_overlap, (f for f in functions if not f.get("build_error"))):
        a = f["_wl_set"]
        best, arg = 0.0, None
        for iso, b in v3_sets.items():
            j = len(a & b) / len(a | b)
            if j > best:
                best, arg = j, iso
        row["nearest_v3_wl_jaccard"] = round(best, 4)
        row["nearest_v3_function"] = reps[arg]["function_id"] if arg else None

    # duplicate clusters: union of equal normalised text / equal model input across pilot and v3
    uf = S.UnionFind([f["function_id"] for f in functions if not f.get("build_error")])
    seen = {}
    for f in functions:
        if f.get("build_error"):
            continue
        for k in ("function_text", "model_input_sha256"):
            key = (k, f[k])
            if key in seen:
                uf.union(seen[key], f["function_id"])
            else:
                seen[key] = f["function_id"]
    for f in functions:
        if not f.get("build_error"):
            f["duplicate_cluster"] = "dup:" + uf.find(f["function_id"])
            f["v3_duplicate"] = any(len(by_key[k].get(f[k], [])) for k in ("function_text", "model_input_sha256"))
            f["clone_family"] = fam_map[f["source_id"]]
            del f["_wl_set"]
    for fo in files_out:
        fo["clone_family"] = fam_map[fo["source_id"]]
        del fo["normalised_lines"]

    ok = [f for f in functions if not f.get("build_error")]
    clusters = Counter(f["duplicate_cluster"] for f in ok)
    summary = {
        "representation": G.REPRESENTATION_VERSION, "feature_dim": G.FEATURE_DIM,
        "num_relations": G.NUM_RELATIONS, "store_commit": COMMIT,
        "files": len(files_out), "functions": len(functions),
        "build_errors": sum(bool(f.get("build_error")) for f in functions),
        "files_tree_has_error": sum(fo["tree_has_error"] for fo in files_out),
        "functions_has_error": sum(f["has_error"] for f in ok),
        "functions_truncated": sum(f["truncated"] for f in ok),
        "functions_with_unknown_kinds": sum(bool(f["unknown_kinds"]) for f in ok),
        "unknown_kinds": dict(sum((Counter(f["unknown_kinds"]) for f in ok), Counter())),
        "integrity_failures": sum(not (i["x_shape_ok"] and i["x_finite_in_0_1"] and all(i["one_hot_exact"].values())
                                       and i["edge_index_in_range"] and i["edge_type_in_range"]
                                       and i["reverse_edges_paired"])
                                  for i in (f["integrity"] for f in ok)),
        "pack_round_trip_failures": sum(not f["pack_round_trip"] for f in ok),
        "comment_invariance_hash_changes": sum(fo["comment_invariance"]["hash_changed"] for fo in files_out),
        "comment_invariance_span_changes": sum(not fo["comment_invariance"]["same_spans"] for fo in files_out),
        "annotation_invariance_hash_changes": sum(fo["annotation_invariance"]["hash_changed"] for fo in files_out),
        "solc_syntax_accepted": sum(fo["solc_parse_check"].get("syntax_accepted", False) for fo in files_out),
        "solc_parse_modes": dict(Counter(fo["solc_parse_check"].get("mode") for fo in files_out)),
        "resolved_solc_status": dict(Counter(fo["resolved_solc_status"] for fo in files_out)),
        "resolved_solc_violates_pragma": sum(fo["resolved_solc_satisfies_pragma"] is False for fo in files_out),
        "v3_arith_disagrees_with_resolved_solc": sum(fo["v3_arith_agrees_with_resolved_solc"] is False
                                                     for fo in files_out),
        "v3_version_contexts": dict(Counter(fo["v3_version_context"]["version"] + "/" + fo["v3_version_context"]["arith"]
                                            for fo in files_out)),
        "files_with_imports": sum(bool(fo["imports"]) for fo in files_out),
        "imports_total": sum(len(fo["imports"]) for fo in files_out),
        "imports_resolvable_in_store": sum(fo["imports_resolvable_in_store"] for fo in files_out),
        "functions_with_unresolved_base_contracts": sum(f["constructs"]["unresolved_base_contracts"] > 0 for f in ok),
        "functions_with_unresolved_calls": sum(f["constructs"]["unresolved_calls"] > 0 for f in ok),
        "constructs_total": dict(sum((Counter(fo["constructs"]) for fo in files_out), Counter())),
        "arith_semantics_total": dict(sum((Counter(f["arith_semantics_of_operators"]) for f in ok), Counter())),
        "solidifi_injection_suffixes": sum(fo["solidifi_injection_suffixes"] for fo in files_out),
        "smartbugs_annotations": sum(fo["smartbugs_annotations"] for fo in files_out),
        "overlap_v3": {
            "source_sha256": sum(o["source_sha256_in_v3"] for o in file_overlap),
            "clone_family_merges": sum(o["clone_family_merge_with_v3"] for o in file_overlap),
            "max_clone_jaccard": max(o["max_clone_jaccard_vs_v3"] for o in file_overlap),
            **{k: sum(r[f"v3_{k}_matches"] > 0 for r in fn_overlap)
               for k in ("function_text_sha256", "function_text", "exact_input_sha256",
                         "model_input_sha256", "typed_wl_sha256")},
            "nearest_wl_jaccard_ge_0.8": sum(r["nearest_v3_wl_jaccard"] >= 0.8 for r in fn_overlap),
            "nearest_wl_jaccard_ge_0.9": sum(r["nearest_v3_wl_jaccard"] >= 0.9 for r in fn_overlap),
        },
        "pilot_internal": {"clone_families": len(set(fam_map.values())), "clone_edges": fam_edges,
                           "duplicate_clusters": len(clusters),
                           "functions_in_multi_member_clusters": sum(c for c in clusters.values() if c > 1)},
        "v3_inputs_compared": {"functions": len(v3_fns), "isomorphic_inputs": len(reps), "sources": len(v3_src)},
        "v3_functions_json_sha256": hashlib.sha256((V3 / "functions.json").read_bytes()).hexdigest(),
        "generated_by": "scripts/phase2f_pilot_validate.py",
    }
    OUT.mkdir(parents=True)
    for name, obj in (("files.json", files_out), ("functions.json", functions),
                      ("dedup.json", {"files": file_overlap, "functions": fn_overlap}),
                      ("summary.json", summary)):
        with open(OUT / name, "x") as fh:
            json.dump(obj, fh, indent=1, default=lambda o: sorted(o) if isinstance(o, (set, frozenset)) else str(o))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
