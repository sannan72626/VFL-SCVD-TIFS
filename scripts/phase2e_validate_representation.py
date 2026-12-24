"""Representation validation of data/function_graphs_v3 (Phase 2E).

    env -u PURECHAIN_PRIVATE_KEY PYTHONPATH=<tree-sitter overlay> \
        .venv/bin/python -B scripts/phase2e_validate_representation.py

Reads data/function_graphs_v3 (written by scripts/build_function_graphs_v3.py)
and writes phase2e/representation_validation.json (refuses to overwrite). No
model is trained. The Phase 2D audit functions are imported unchanged from
scripts/phase2d_representation_audit.py and run against the v3 records.

  A  storage integrity: every stored graph reloads with weights_only=True, its
     file hash and model-input hash match functions.json, and a fresh build
     from the source reproduces the stored model input
  B  vocabulary (grammar check, kinds absent from the data, <unk> fallbacks)
  C  comment / annotation and identifier-renaming invariance (every function)
  D  minimal pairs G1-G15 and S1-S10
  E  feature invariants on the stored tensors: one kind/field/ordinal per node,
     reverse-edge pairing, function context on the root node, arithmetic
     context consistent with the pragma, modifier categories, CFG and typed
     call edges present where the syntax requires them
  F  unknown / unresolved / truncated / unsupported constructs
  G  per-relation in-degree distribution and structural attention degeneracy
     (GATConv runs without self loops: a node with one in-edge of a relation
     always gives that edge attention weight 1)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import dataset_v3 as D  # noqa: E402
from src import graph_v3 as G  # noqa: E402

V3 = ROOT / "data" / "function_graphs_v3"
V2 = ROOT / "data" / "function_graphs_v2"


def load_phase2d_audit():
    spec = importlib.util.spec_from_file_location(
        "phase2d_representation_audit", ROOT / "scripts" / "phase2d_representation_audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def group_slice(name: str) -> slice:
    lay = G.feature_layout()[name]
    return slice(lay["offset"], lay["offset"] + len(lay["values"]))


def group_value(x: np.ndarray, name: str) -> list:
    """Per node: the value of a one-hot group, or None when no bit is set."""
    vals = G.feature_layout()[name]["values"]
    sub = x[:, group_slice(name)]
    idx = sub.argmax(1)
    return [vals[i] if sub[r, i] > 0 else None for r, i in enumerate(idx)]


# ----------------------------------------------------------------------------- A

def integrity(functions: list[dict], by_path: dict) -> dict:
    c = Counter()
    bad = []
    for f in functions:
        p = ROOT / f["graph_path"]
        if sha256_file(p) != f["graph_file_sha256"]:
            c["file_hash_mismatch"] += 1
            bad.append(f["function_id"])
            continue
        try:
            d = D.load_graph(p, f["model_input_sha256"])
        except D.DatasetIntegrityError:
            c["model_input_mismatch"] += 1
            bad.append(f["function_id"])
            continue
        c["reloaded_ok"] += 1
        c["exact_hash_ok"] += D.exact_input_hash(d) == f["exact_input_sha256"]
    for path, recs in by_path.items():
        ctx = G.FileContext((ROOT / path).read_bytes())
        fns = G.function_nodes(ctx.tree.root_node)
        for r in recs:
            same = G.model_input_hash(G.to_data(G.build_function(ctx, fns[r["fn_index"]]))) \
                == r["model_input_sha256"]
            c["rebuild_identical" if same else "rebuild_changed"] += 1
    return {"counts": dict(c), "examples": bad[:10]}


# ----------------------------------------------------------------------------- E

def feature_invariants(functions: list[dict], src_version: dict) -> dict:
    c = Counter()
    ex = defaultdict(list)
    nt = len(G.EDGE_TYPES)
    arith_by_file = Counter()

    def fail(key, fid):
        c[key] += 1
        if len(ex[key]) < 5:
            ex[key].append(fid)

    for f in functions:
        d = D.load_graph(ROOT / f["graph_path"])
        x = d.x.numpy()
        fid = f["function_id"]
        for grp in ("kind", "field", "ordinal"):
            if not (x[:, group_slice(grp)].sum(1) == 1).all():
                fail(f"nodes_without_exactly_one_{grp}", fid)
        dep = x[:, G.OFFSETS["depth"]]
        if (dep < 0).any() or (dep > 1).any():
            fail("depth_out_of_range", fid)
        pad = G.OFFSETS["kind"] + G.KINDS.index(G.PAD)
        if x[:, pad].any():
            fail("pad_kind_on_a_node", fid)
        s, t, r = (d.edge_index[0].tolist(), d.edge_index[1].tolist(), d.edge_type.tolist())
        fwd = Counter((a, b, e) for a, b, e in zip(s, t, r) if e < nt)
        rev = Counter((b, a, e - nt) for a, b, e in zip(s, t, r) if e >= nt)
        if fwd != rev:
            fail("reverse_edges_unpaired", fid)
        if any(a == b for a, b in zip(s, t)):
            fail("self_loops", fid)
        kinds = group_value(x, "kind")
        # function context lives on node 0; the visibility / state_mutability keyword nodes
        # repeat the root's value (src/graph_v3.py _features), nothing else may carry it
        keyword = {"visibility": "visibility", "mutability": "state_mutability"}
        for grp in ("fn_kind", "visibility", "mutability", "container", "version"):
            col = x[:, group_slice(grp)].sum(1)
            vals = group_value(x, grp)
            others = [i for i in range(1, len(col)) if col[i]]
            if col[0] != 1 or any(kinds[i] != keyword.get(grp) or vals[i] != vals[0]
                                  for i in others):
                fail(f"{grp}_not_exactly_on_root", fid)
            elif others:
                c[f"{grp}_repeated_on_keyword_node"] += 1
        ver = src_version[f["source_id"]]
        root_ver = group_value(x[:1], "version")[0]
        admits = {v for v, on in zip(G.feature_layout()["admits"]["values"],
                                     x[0, group_slice("admits")]) if on}
        want_admits = {k for k, v in (("pre_0_8", ver["admits_pre_0_8"]),
                                      ("0_8_plus", ver["admits_0_8_plus"])) if v}
        if root_ver != ver["version"] or admits != want_admits:
            fail("root_version_differs_from_pragma", fid)
        # arithmetic: every arithmetic operator node carries an arithmetic context
        ops = group_value(x, "operator")
        ar = group_value(x, "arith")
        for o, a in zip(ops, ar):
            if o in G.ARITH_OPS:
                c["arith_operator_nodes"] += 1
                arith_by_file[(ver["arith"], a)] += 1
                if a is None:
                    fail("arith_operator_without_context", fid)
                elif a not in (ver["arith"], "unchecked_block", "safemath_library"):
                    fail("arith_context_inconsistent_with_pragma", fid)
                elif a == "unchecked_block" and not ver["admits_0_8_plus"]:
                    fail("unchecked_block_without_0_8", fid)
        kc = Counter(kinds)
        mods = group_value(x, "modifier")
        for k, m in zip(kinds, mods):
            if k == "modifier_invocation":
                c["modifier_invocations"] += 1
                c[f"modifier_invocation_category:{m}"] += 1
        rc = Counter(G.relation_name(e) for e in r)
        stmts = sum(kc[k] for k in G._STATEMENTS)
        if stmts and rc["cfg_next"] == 0:       # the entry node always links to the first statement
            fail("statements_without_cfg_next", fid)
        for i in (i for i, k in enumerate(kinds) if k == "if_statement"):
            out_cfg = {e for a, e in zip(s, r) if a == i and 1 <= e <= 4}
            if 2 in out_cfg:
                continue
            reached = any(b == i and 1 <= e <= 4 for b, e in zip(t, r))
            kids = sorted(b for a, b, e in zip(s, t, r) if e == 0 and a == i)
            blocks = [j for j in kids if kinds[j] == "block_statement"]
            empty_true = bool(blocks) and not any(a == blocks[0] and e == 0 for a, e in zip(s, r))
            if not reached:
                c["if_unreachable_without_cfg_edges"] += 1
            elif empty_true and not out_cfg:
                c["if_with_empty_branches_and_no_successor"] += 1
            else:
                fail("if_without_cfg_true", fid)
        loops = kc["for_statement"] + kc["while_statement"] + kc["do_while_statement"]
        if loops and rc["cfg_back"] == 0:
            fail("loop_without_cfg_back", fid)
        calls = group_value(x, "call_kind")
        if any(ck == "call_value" for ck in calls) and rc["call_value"] == 0:
            fail("call_value_without_call_value_edge", fid)
        if kc["call_expression"] and rc["call_receiver"] == 0 and any(
                ck in ("external_member_call", "call_plain", "send", "transfer_eth",
                       "delegatecall", "call_value") for ck in calls):
            fail("member_call_without_receiver_edge", fid)
        c["functions"] += 1
    explained = ("visibility_repeated_on_keyword_node", "mutability_repeated_on_keyword_node",
                 "if_unreachable_without_cfg_edges", "if_with_empty_branches_and_no_successor")
    return {"violations": {k: v for k, v in c.items() if k not in (
                "functions", "arith_operator_nodes", "modifier_invocations") + explained
                and not k.startswith("modifier_invocation_category")},
            "explained_by_design": {k: c[k] for k in explained},
            "examples": dict(ex),
            "checked": {"functions": c["functions"], "arith_operator_nodes": c["arith_operator_nodes"],
                        "modifier_invocations": c["modifier_invocations"]},
            "modifier_invocation_categories": {k.split(":", 1)[1]: v for k, v in c.items()
                                               if k.startswith("modifier_invocation_category")},
            "modifier_invocation_note": "None = solc 0.4 `constant`, a mutability keyword the "
                                        "grammar parses as a modifier (src/graph_v3.py _function_context)",
            "arith_context_by_pragma_context": {f"{a}->{b}": n for (a, b), n
                                                in sorted(arith_by_file.items(), key=str)}}


# ----------------------------------------------------------------------------- F

def constructs(functions: list[dict], ledger: dict) -> dict:
    keys = list(functions[0]["constructs"])
    def agg(rows):
        return {"functions": len(rows),
                **{f"with_{k}": sum(r["constructs"][k] > 0 for r in rows) for k in keys},
                "total_unk_kind_nodes": sum(r["constructs"]["unk_kind_nodes"] for r in rows),
                "total_unresolved_identifiers": sum(r["constructs"]["unresolved_identifiers"]
                                                    for r in rows)}
    by = defaultdict(list)
    for f in functions:
        by[f"dataset:{f['dataset']}"].append(f)
        lab = ledger[f["function_id"]]["supervised_label"]
        by[f"supervised_label:{lab}"].append(f)
    return {"all": agg(functions), **{k: agg(v) for k, v in sorted(by.items())}}


# ----------------------------------------------------------------------------- G

def degrees(functions: list[dict], ledger: dict) -> dict:
    """In-degree per relation over distinct model inputs and over supervised rows."""
    rels = [G.relation_name(r) for r in range(G.NUM_RELATIONS)]
    distinct = {}
    for f in functions:
        distinct.setdefault(f["model_input_sha256"], f)
    weight = Counter(f["model_input_sha256"] for f in functions
                     if ledger[f["function_id"]]["supervised_label"] is not None)

    def bucket(k):
        return "0" if k == 0 else "1" if k == 1 else "2-3" if k <= 3 else "4-7" if k <= 7 else "8+"

    res = {"distinct_inputs": {}, "supervised_rows": {}}
    for view, items in (("distinct_inputs", [(h, 1) for h in distinct]),
                        ("supervised_rows", list(weight.items()))):
        nodes = Counter()
        edges_into_single = Counter()
        edges = Counter()
        hist = {r: Counter() for r in rels}
        maxdeg = Counter()
        for h, w in items:
            d = D.load_graph(ROOT / distinct[h]["graph_path"])
            n = d.num_nodes
            nodes["nodes"] += n * w
            for r in range(G.NUM_RELATIONS):
                m = d.edge_type == r
                deg = torch.bincount(d.edge_index[1, m], minlength=n)
                for k, cnt in Counter(deg.tolist()).items():
                    hist[rels[r]][bucket(k)] += cnt * w
                edges[rels[r]] += int(m.sum()) * w
                tgt = d.edge_index[1, m]
                edges_into_single[rels[r]] += int((deg[tgt] == 1).sum()) * w
                maxdeg[rels[r]] = max(maxdeg[rels[r]], int(deg.max()) if n else 0)
        total = nodes["nodes"]
        res[view] = {
            "nodes": total,
            "per_relation": {r: {
                "edges": edges[r],
                "node_in_degree_share": {b: round(hist[r][b] / total, 4) for b in
                                         ("0", "1", "2-3", "4-7", "8+")},
                "nodes_with_in_edges": sum(v for b, v in hist[r].items() if b != "0"),
                "share_of_receiving_nodes_with_single_in_edge":
                    round(hist[r]["1"] / max(1, sum(v for b, v in hist[r].items() if b != "0")), 4),
                "share_of_edges_with_attention_fixed_at_1":
                    round(edges_into_single[r] / max(1, edges[r]), 4),
                "max_in_degree": maxdeg[r]} for r in rels},
        }
    deg_any = res["distinct_inputs"]["per_relation"]
    res["degenerate_relations"] = sorted(r for r, v in deg_any.items()
                                         if v["edges"] and v["share_of_edges_with_attention_fixed_at_1"] >= 0.99)
    res["note"] = ("GATConv(add_self_loops=False): when a node has one in-edge of relation r, the "
                   "softmax over its r-neighbours is 1, so attention cannot weight that edge and the "
                   "relation reduces to a learned linear message. This is structural; it is not a "
                   "defect of the data, and no architectural change is made in Phase 2E.")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="phase2e/representation_validation.json")
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    A2D = load_phase2d_audit()
    functions = json.loads((V3 / "functions.json").read_text())
    ledger = {r["function_id"]: r for r in json.loads((V3 / "label_ledger.json").read_text())}
    sources = {s["source_id"]: s for s in json.loads((V3 / "sources.json").read_text())}
    by_path = defaultdict(list)
    for f in functions:
        by_path[f["path"]].append(f)
    v2_ledger = {r["function_id"]: r for r in json.loads((V2 / "label_ledger.json").read_text())}

    record = {"status": "validation; no training", "representation": G.REPRESENTATION_VERSION,
              "inputs_sha256": {p: sha256_file(ROOT / p) for p in (
                  "data/function_graphs_v3/functions.json", "data/function_graphs_v3/label_ledger.json",
                  "data/function_graphs_v3/build_info.json", "src/graph_v3.py", "src/dataset_v3.py",
                  "scripts/phase2d_representation_audit.py")}}
    print("A integrity"); record["A_integrity"] = integrity(functions, by_path)
    print("B vocabulary"); record["B_vocabulary"] = A2D.vocabulary(by_path)
    print("C invariance"); record["C_comment_invariance"] = A2D.comment_invariance(by_path)
    record["C_rename_invariance"] = A2D.rename_invariance(by_path)
    print("D pairs"); record["D_minimal_pairs"] = A2D.minimal_pairs(functions, v2_ledger) + A2D.extra_pairs()
    print("E features"); record["E_feature_invariants"] = feature_invariants(
        functions, {k: s["version_context"] for k, s in sources.items()})
    print("F constructs"); record["F_constructs"] = constructs(functions, ledger)
    print("G degrees"); record["G_degrees"] = degrees(functions, ledger)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, default=str))
    print(json.dumps(record["A_integrity"]))
    v = record["B_vocabulary"]
    print(json.dumps({k: v[k] for k in v if k != "kind_counts"}))
    print(json.dumps(record["C_comment_invariance"]["counts"]), json.dumps(record["C_rename_invariance"]["counts"]))
    for p in record["D_minimal_pairs"]:
        print(p["id"], "PASS" if p["passes"] else "FAIL", p["expectation"], p["exact_equal"],
              p["typed_isomorphic"], p["differs_in"])
    e = record["E_feature_invariants"]
    print(json.dumps({k: e[k] for k in ("violations", "explained_by_design", "checked", "modifier_invocation_categories",
                                         "arith_context_by_pragma_context")}, indent=1))
    print(json.dumps(record["F_constructs"]["all"], indent=1))
    print(json.dumps(record["G_degrees"]["degenerate_relations"]))
    for r, s in record["G_degrees"]["distinct_inputs"]["per_relation"].items():
        print(r, s["edges"], s["node_in_degree_share"], s["share_of_edges_with_attention_fixed_at_1"],
              s["max_in_degree"])


if __name__ == "__main__":
    main()
