"""Representation-fidelity audit of the function graphs FunctionGAT reads (Phase 2C).

    env -u PURECHAIN_PRIVATE_KEY PYTHONPATH=<tree-sitter overlay> \
        .venv/bin/python -B scripts/phase2c_representation_audit.py

Read-only over data/function_graphs_v2 and the benchmark sources. Writes
phase2c/representation_audit.json (refuses to overwrite). No model is trained.

Parts:
  A  node-type coverage of the 41-dim encoding (re-parse of every v2 source,
     checked bit-for-bit against the stored model inputs)
  B  where the security columns 33-40 come from (comments, keywords, operators)
  C  annotation comments inside SmartBugs functions (label text in the graph)
  D  truncation against the label evidence, and bodiless declarations
  E  per-class prevalence of the security columns and cross-class groups that
     differ only in those columns (one row per isomorphic input)
  F  identical model inputs whose sources differ, including out-of-task rows
  G  constructed minimal pairs derived from real SmartBugs and SolidiFI
     functions; these are counterfactual edits for the audit, not dataset samples
  H  whether each positive function contains the vulnerable operation itself
     (a "sink"), or is labelled only because it lies inside an injected span
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ast_parser import SolidityASTParser  # noqa: E402
from src.graph_identity import (canonical_model_input_hash, exact_model_input_hash,  # noqa: E402
                                isomorphic)

V2 = ROOT / "data" / "function_graphs_v2"
SEC_NAMES = ["ext_call", "state_write", "timestamp", "blockhash", "arith_fn", "tx_origin",
             "payable_fn", "has_call_fn"]
CLASS = {0: "negative", 1: "reentrancy", 2: "arithmetic", 3: "timestamp"}
COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
ANNOT_RE = re.compile(r"<yes>\s*<report>", re.I)


def walk(fn_node, limit: int) -> list:
    """Same pre-order and cut-off as SolidityASTParser._traverse_fn."""
    out = []

    def rec(n):
        if len(out) >= limit:
            return
        out.append(n)
        for c in n.children:
            rec(c)
    rec(fn_node)
    return out


def class_of(row: dict) -> str:
    return CLASS[row["label"]] if row["status"] in ("positive", "negative") else row["status"]


# ----------------------------------------------------------------------------- A-D

def reparse(parser: SolidityASTParser, functions: list[dict], ledger: dict) -> dict:
    by_source = defaultdict(list)
    for f in functions:
        by_source[f["path"]].append(f)
    lang = parser.LANGUAGE
    cols = {t: i for i, t in enumerate(parser.IMPORTANT_NODE_TYPES)}

    type_counts = Counter()          # (type, named, column) -> nodes
    mismatches, per_fn = [], {}
    for path, fns in sorted(by_source.items()):
        src = (ROOT / path).read_bytes()
        tree = parser.parser.parse(src)
        fn_nodes = parser._find_function_nodes(tree.root_node)
        parsed = parser.parse_functions(str(ROOT / path))
        parsed_by_idx = {p["fn_index"]: p for p in parsed}
        for f in fns:
            node = fn_nodes[f["fn_index"]]
            nodes = walk(node, parser._MAX_FN_NODES)
            p = parsed_by_idx[f["fn_index"]]
            data = parser.to_pyg_data_function(p, -1)
            if (exact_model_input_hash(data) != f["exact_model_input_sha256"]
                    or [n.type for n in nodes] != [n["type"] for n in p["nodes"]]):
                mismatches.append(f["function_id"])
                continue
            for n in nodes:
                type_counts[(n.type, n.is_named, cols.get(n.type, parser.NODE_TYPE_OTHER))] += 1
            fn_src = parser._node_text(node)
            code = COMMENT_RE.sub(" ", fn_src)
            comments = [n for n in nodes if n.type == "comment"]
            x = data.x.numpy()
            comment_idx = [i for i, n in enumerate(nodes) if n.type == "comment"]
            code_idx = [i for i, n in enumerate(nodes) if n.type != "comment"
                        and not any(c.start_byte <= n.start_byte < c.end_byte for c in comments)]
            per_fn[f["function_id"]] = {
                "comment_nodes": len(comments),
                "annotation_comment_nodes": sum(bool(ANNOT_RE.search(parser._node_text(c)))
                                                for c in comments),
                # function-level flags: regex over the whole text vs over code only
                "arith_flag": bool(parser._ARITH_RE.search(fn_src)),
                "arith_flag_code_only": bool(parser._ARITH_RE.search(code)),
                "payable_flag": "payable" in fn_src.lower(),
                "payable_keyword": any(n.type == "state_mutability" and parser._node_text(n) == "payable"
                                       for n in walk(node, 10**9)),
                "has_call_flag": bool(parser._EXT_CALL_RE.search(fn_src)),
                "has_call_flag_code_only": bool(parser._EXT_CALL_RE.search(code)),
                # node-level timestamp column set only on comment nodes
                "timestamp_nodes_comment": int(x[comment_idx, parser.SEC_TIMESTAMP].sum()) if comment_idx else 0,
                "timestamp_nodes_code": int(x[code_idx, parser.SEC_TIMESTAMP].sum()) if code_idx else 0,
                "timestamp_in_code": bool(parser._TIMESTAMP_RE.search(code)),
                "block_number_in_code": bool(re.search(r"\bblock\.number\b", code)),
                "has_body": node.child_by_field_name("body") is not None,
                "last_included_line": nodes[-1].start_point[0] + 1,
                "truncated": f["truncated"],
            }

    # A: columns
    col_nodes = Counter()
    for (t, named, c), k in type_counts.items():
        col_nodes[c] += k
    total = sum(col_nodes.values())
    other = {f"{t}{'' if named else ' (token)'}": k for (t, named, c), k in type_counts.items()
             if c == parser.NODE_TYPE_OTHER}
    other_named = Counter({t: k for t, k in other.items() if not t.endswith("(token)")})
    other_tokens = Counter({t: k for t, k in other.items() if t.endswith("(token)")})
    operators = {t: k for t, k in other_tokens.items()
                 if re.fullmatch(r"[^\w\s(){}\[\];,.]+ \(token\)", t)}
    dead = []
    for t, i in cols.items():
        if col_nodes.get(i, 0):
            continue
        try:
            kind = lang.id_for_node_kind(t, True)
        except Exception:
            kind = None
        dead.append({"column": i, "type": t, "grammar_kind_id": kind})
    coverage = {
        "functions_reparsed": len(per_fn),
        "model_input_mismatches": len(mismatches),
        "nodes": total,
        "nodes_in_other_column": col_nodes[parser.NODE_TYPE_OTHER],
        "share_other": round(col_nodes[parser.NODE_TYPE_OTHER] / total, 4),
        "share_other_tokens": round(sum(other_tokens.values()) / total, 4),
        "share_other_named": round(sum(other_named.values()) / total, 4),
        "nodes_by_column": {f"{i}:{t}": col_nodes.get(i, 0) for t, i in cols.items()},
        "column_30_collision": ("delegatecall_expression is list index 30, which is also "
                                "NODE_TYPE_PAD = 30"),
        "never_emitted_columns": dead,
        "top_named_types_in_other": other_named.most_common(30),
        "operator_tokens_in_other": dict(sorted(operators.items(), key=lambda kv: -kv[1])),
        "top_tokens_in_other": other_tokens.most_common(25),
    }
    return {"coverage": coverage, "per_fn": per_fn, "mismatches": mismatches[:20]}


def flag_provenance(per_fn: dict, ledger: dict) -> dict:
    tab = defaultdict(Counter)
    for fid, r in per_fn.items():
        c = class_of(ledger[fid])
        t = tab[c]
        t["functions"] += 1
        t["comment_nodes>0"] += r["comment_nodes"] > 0
        t["annotation_comment_nodes>0"] += r["annotation_comment_nodes"] > 0
        t["arith_flag"] += r["arith_flag"]
        t["arith_flag_only_from_comments"] += r["arith_flag"] and not r["arith_flag_code_only"]
        t["payable_flag"] += r["payable_flag"]
        t["payable_flag_without_payable_keyword"] += r["payable_flag"] and not r["payable_keyword"]
        t["has_call_flag_only_from_comments"] += r["has_call_flag"] and not r["has_call_flag_code_only"]
        t["timestamp_col_set_on_comment_nodes"] += r["timestamp_nodes_comment"] > 0
        t["timestamp_col_only_on_comment_nodes"] += (r["timestamp_nodes_comment"] > 0
                                                     and r["timestamp_nodes_code"] == 0)
        t["block_number_in_code"] += r["block_number_in_code"]
        t["block_number_without_timestamp_col"] += (r["block_number_in_code"]
                                                    and r["timestamp_nodes_code"] == 0)
        t["no_body"] += not r["has_body"]
        t["truncated"] += r["truncated"]
    return {k: dict(v) for k, v in sorted(tab.items())}


def truncation_vs_evidence(per_fn: dict, ledger: dict) -> dict:
    out = Counter()
    examples = []
    for fid, r in per_fn.items():
        if not r["truncated"]:
            continue
        row = ledger[fid]
        lines = [i["start"] for i in row.get("injections", [])] + \
                [a["line"] for a in row.get("annotations", [])]
        c = class_of(row)
        out[f"{c}:truncated"] += 1
        if lines and min(lines) > r["last_included_line"]:
            out[f"{c}:all_label_evidence_beyond_cut"] += 1
            examples.append({"function_id": fid, "evidence_lines": sorted(lines),
                             "last_included_line": r["last_included_line"]})
        elif lines and max(lines) > r["last_included_line"]:
            out[f"{c}:some_label_evidence_beyond_cut"] += 1
    return {"counts": dict(sorted(out.items())), "examples": examples[:10]}


# ----------------------------------------------------------------------------- E-F

def load(fid_to_path: dict, fid: str):
    return torch.load(ROOT / fid_to_path[fid], weights_only=False)


def structure_only_hash(data, keep: int) -> str:
    x = data.x[:, :keep].numpy()
    ei = data.edge_index.numpy()
    order = np.lexsort((ei[1], ei[0])) if ei.size else np.zeros(0, dtype=np.int64)
    h = hashlib.sha256(x.tobytes())
    h.update(np.ascontiguousarray(ei[:, order]).astype(np.int64).tobytes())
    return h.hexdigest()


def column_stats(functions: list[dict], ledger: dict, inputs: dict, per_fn: dict) -> dict:
    fid_to_path = {f["function_id"]: f["graph_path"] for f in functions}
    reps = {}
    for f in functions:
        row = ledger[f["function_id"]]
        if row["status"] in ("positive", "negative"):
            reps.setdefault(inputs[f["function_id"]]["isomorphic_input"], f["function_id"])
    prev = defaultdict(Counter)
    groups = {33: defaultdict(set), 32: defaultdict(set)}
    for fid in reps.values():
        d = load(fid_to_path, fid)
        c = CLASS[ledger[fid]["label"]]
        prev[c]["inputs"] += 1
        anyc = (d.x[:, 33:41] > 0).any(dim=0).tolist()
        for name, v in zip(SEC_NAMES, anyc):
            prev[c][name] += bool(v)
        prev[c]["comment_node"] += per_fn[fid]["comment_nodes"] > 0
        prev[c]["no_body"] += not per_fn[fid]["has_body"]
        for keep in groups:
            groups[keep][structure_only_hash(d, keep)].add(ledger[fid]["label"])
    cross = {}
    for keep, g in groups.items():
        mixed = [sorted(v) for v in g.values() if len(v) > 1]
        cross[{33: "without_columns_33_40", 32: "without_columns_32_40"}[keep]] = {
            "distinct": len(g), "cross_class_groups": len(mixed),
            "label_sets": Counter(tuple(m) for m in mixed).most_common()}
    return {"prevalence_by_class_one_row_per_input": {k: dict(v) for k, v in prev.items()},
            "cross_class_groups_if_security_columns_removed": cross,
            "note": "exact canonical hashes; isomorphic merges would only add groups"}


def text_of(f: dict) -> str:
    b = (ROOT / f["path"]).read_bytes()[f["start_byte"]:f["end_byte"]]
    return b.decode("utf-8", errors="replace")


def same_input_different_source(functions: list[dict], ledger: dict, inputs: dict) -> dict:
    groups = defaultdict(list)
    for f in functions:
        groups[inputs[f["function_id"]]["isomorphic_input"]].append(f)
    multi_text = mixed = mixed_rows = 0
    pair_kinds = Counter()
    examples = []
    for iso, fs in groups.items():
        texts = {inputs[f["function_id"]]["function_text"] for f in fs}
        statuses = {class_of(ledger[f["function_id"]]) for f in fs}
        multi_text += len(texts) > 1
        if len(statuses) > 1:
            mixed += 1
            mixed_rows += len(fs)
            pair_kinds[" | ".join(sorted(statuses))] += 1
            if len(examples) < 6:
                seen, ex = set(), []
                for f in fs:
                    s = class_of(ledger[f["function_id"]])
                    if s in seen:
                        continue
                    seen.add(s)
                    row = ledger[f["function_id"]]
                    ex.append({"status": s, "category": f["category"], "function_id": f["function_id"],
                               "lines": f"{f['path']}:{f['start_line']}-{f['end_line']}",
                               "reason": row["reason"], "text": text_of(f)[:400]})
                examples.append({"isomorphic_input": iso[:16], "rows": len(fs), "members": ex})
    return {"isomorphic_inputs": len(groups),
            "inputs_with_more_than_one_source_text": multi_text,
            "inputs_mixing_statuses_incl_out_of_task": mixed,
            "rows_in_those_inputs": mixed_rows,
            "status_combinations": dict(pair_kinds.most_common()),
            "examples": examples}


# ----------------------------------------------------------------------------- G

def ablated(d, keep: int):
    return SimpleNamespace(x=d.x[:, :keep], edge_index=d.edge_index)


def solidifi_marked(functions: list[dict], ledger: dict, label: int, marker: str) -> tuple:
    for f in sorted(functions, key=lambda f: f["function_id"]):
        row = ledger[f["function_id"]]
        if f["dataset"] == "solidifi" and row["status"] == "positive" and row["label"] == label:
            t = text_of(f)
            if marker in t:
                src = (ROOT / f["path"]).read_text(errors="replace")
                ver = re.search(r"pragma solidity\s*[\^>=<]*\s*([0-9.]+)", src).group(1)
                return f, t, ver
    raise LookupError(marker)


def minimal_pairs(parser: SolidityASTParser, functions: list[dict], ledger: dict) -> list[dict]:
    sb = ROOT / "data" / "smartbugs_curated" / "dataset"

    def fn_text(path: Path, name: str) -> str:
        src = path.read_bytes()
        tree = parser.parser.parse(src)
        for n in parser._find_function_nodes(tree.root_node):
            if parser._get_fn_name(n) == name:
                return parser._node_text(n)
        raise KeyError(name)

    def edit(text: str, old: str, new: str) -> str:
        assert old in text, (old, text)
        return text.replace(old, new, 1)

    dao = sb / "reentrancy" / "simple_dao.sol"
    add = sb / "arithmetic" / "integer_overflow_add.sol"
    tc = sb / "time_manipulation" / "timed_crowdsale.sol"
    w = fn_text(dao, "withdraw")
    w_clean = edit(w, "      // <yes> <report> REENTRANCY\n", "")
    call, upd = "bool res = msg.sender.call.value(amount)();", "credit[msg.sender]-=amount;"
    w_cei = edit(edit(w_clean, call, "@@CALL@@"), upd, call).replace("@@CALL@@", upd)
    r = fn_text(add, "run")
    r_clean = edit(r, "        // <yes> <report> ARITHMETIC\n", "")
    s = fn_text(tc, "isSaleFinished")
    s_clean = edit(s, "    // <yes> <report> TIME_MANIPULATION\n", "")
    q = fn_text(dao, "queryCredit")
    send_fn = ("function pay(uint amount) {\n    msg.sender.send(amount);\n  }")
    re_f, re_t, re_v = solidifi_marked(functions, ledger, 1, "//bug")
    ar_f, ar_t, ar_v = solidifi_marked(functions, ledger, 2, "// overflow bug")

    pairs = [
        ("reentrancy: external call before vs after the balance update (checks-effects-interactions)",
         dao, w_clean, w_cei, "0.4.2", "0.4.2", "different security semantics"),
        ("reentrancy: modifier nonReentrant vs onlyOwner on the vulnerable function",
         dao, edit(w_clean, "withdraw(uint amount)", "withdraw(uint amount) nonReentrant"),
         edit(w_clean, "withdraw(uint amount)", "withdraw(uint amount) onlyOwner"), "0.4.2", "0.4.2",
         "different security semantics"),
        ("reentrancy: identifier rename credit -> debt",
         dao, w_clean, w_clean.replace("credit", "debt"), "0.4.2", "0.4.2", "same semantics"),
        ("label leakage: SmartBugs function with vs without its <yes> <report> annotation comment",
         dao, w, w_clean, "0.4.2", "0.4.2", "same code"),
        ("label leakage: timestamp function with vs without its annotation comment",
         tc, s, s_clean, "0.4.25", "0.4.25", "same code"),
        ("arithmetic: count += input vs count -= input",
         add, r_clean, edit(r_clean, "count += input", "count -= input"), "0.4.19", "0.4.19",
         "different (overflow vs underflow)"),
        ("arithmetic: count += input vs count |= input",
         add, r_clean, edit(r_clean, "count += input", "count |= input"), "0.4.19", "0.4.19",
         "different (overflow vs no arithmetic)"),
        ("arithmetic: identical function under solc ^0.4.19 vs ^0.8.0 (checked arithmetic)",
         add, r_clean, r_clean, "0.4.19", "0.8.0", "different (0.8 reverts on overflow)"),
        ("timestamp: block.timestamp vs block.number",
         tc, s_clean, edit(s_clean, "block.timestamp", "block.number"), "0.4.25", "0.4.25",
         "both block-dependence (SWC-116)"),
        ("timestamp: block.number vs block.difficulty",
         tc, edit(s_clean, "block.timestamp", "block.number"),
         edit(s_clean, "block.timestamp", "block.difficulty"), "0.4.25", "0.4.25",
         "different (block dependence vs randomness source)"),
        ("label leakage: SolidiFI reentrancy positive with vs without its injected comments",
         ROOT / re_f["path"], re_t, COMMENT_RE.sub("", re_t), re_v, re_v, "same code"),
        ("label leakage: SolidiFI arithmetic positive with vs without its injected comments",
         ROOT / ar_f["path"], ar_t, COMMENT_RE.sub("", ar_t), ar_v, ar_v, "same code"),
        ("timestamp: block.timestamp vs block.difficulty",
         tc, s_clean, edit(s_clean, "block.timestamp", "block.difficulty"), "0.4.25", "0.4.25",
         "different (randomness source, not time)"),
        ("non-semantic: getter with vs without a comment mentioning 'now'",
         dao, q, edit(q, "return credit[to];", "// refund now - see docs\n    return credit[to];"),
         "0.4.2", "0.4.2", "same code"),
        ("unchecked send: send(amount) vs transfer(amount)",
         dao, send_fn, send_fn.replace(".send(", ".transfer("), "0.4.2", "0.4.2",
         "different (send failure is ignored; transfer reverts)"),
    ]

    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, (title, base, a, b, va, vb, semantics) in enumerate(pairs):
            graphs = []
            for j, (body, ver) in enumerate(((a, va), (b, vb))):
                p = Path(tmp) / f"pair{k}_{j}.sol"
                p.write_text(f"pragma solidity ^{ver};\n\ncontract C {{\n  {body}\n}}\n")
                fns = parser.parse_functions(str(p))
                assert len(fns) == 1, (title, len(fns))
                graphs.append(parser.to_pyg_data_function(fns[0], -1))
            ga, gb = graphs
            same_shape = ga.x.shape == gb.x.shape
            iso = isomorphic(ga, gb)
            diff_cols = []
            if same_shape and not iso:
                sa = ga.x.sum(0)
                sb_ = gb.x.sum(0)
                diff_cols = [int(i) for i in torch.nonzero(sa != sb_).flatten()]
            out.append({
                "pair": title, "derived_from": str(Path(base).relative_to(ROOT)),
                "security_semantics": semantics,
                "nodes": [int(ga.num_nodes), int(gb.num_nodes)],
                "edges": [int(ga.edge_index.shape[1]), int(gb.edge_index.shape[1])],
                "exact_equal": exact_model_input_hash(ga) == exact_model_input_hash(gb),
                "canonical_equal": canonical_model_input_hash(ga) == canonical_model_input_hash(gb),
                "isomorphic_model_input": iso,
                # the same check with columns removed: node types + depth (0-32), node types (0-31)
                "isomorphic_without_columns_33_40": iso or isomorphic(ablated(ga, 33), ablated(gb, 33)),
                "isomorphic_node_types_only": iso or isomorphic(ablated(ga, 32), ablated(gb, 32)),
                "column_totals_that_differ": diff_cols,
                "security_columns_a": [int(v) for v in (ga.x[:, 33:41] > 0).any(0)],
                "security_columns_b": [int(v) for v in (gb.x[:, 33:41] > 0).any(0)],
                "a": a, "b": b,
            })
    return out


SINKS = {
    1: re.compile(r"\.(call|send|transfer|delegatecall)\b|\.value\s*\("),
    2: re.compile(r"\+\+|--|[+\-*/%]=?|\*\*|\.(add|sub|mul|div)\s*\("),
    3: re.compile(r"\b(block\.timestamp|now|block\.number)\b"),
}


def sink_presence(functions: list[dict], ledger: dict) -> dict:
    """Positives whose own (comment-free) code lacks the class's operation; heuristic."""
    tab = defaultdict(Counter)
    names = defaultdict(Counter)
    for f in functions:
        row = ledger[f["function_id"]]
        if row["status"] != "positive":
            continue
        c = CLASS[row["label"]]
        code = COMMENT_RE.sub(" ", text_of(f))
        has = bool(SINKS[row["label"]].search(code))
        tab[c]["positives"] += 1
        tab[c]["sink_absent"] += not has
        if not has:
            names[c][(f["dataset"], re.sub(r"\d+$", "", f["function_name"]))] += 1
    return {"definition": {CLASS[k]: v.pattern for k, v in SINKS.items()},
            "counts": {k: dict(v) for k, v in tab.items()},
            "sink_absent_by_function_name": {k: [[*n, m] for n, m in v.most_common(10)]
                                             for k, v in names.items()},
            "caveat": "regex over comment-stripped function text; a heuristic screen, not a label"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="phase2c/representation_audit.json")
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    parser = SolidityASTParser()
    if parser._backend != "tree_sitter_solidity":
        sys.exit(f"parser backend is {parser._backend!r}; tree-sitter is required")
    functions = json.loads((V2 / "functions.json").read_text())
    ledger = {r["function_id"]: r for r in json.loads((V2 / "label_ledger.json").read_text())}
    inputs = json.loads((V2 / "model_inputs.json").read_text())["functions"]

    rp = reparse(parser, functions, ledger)
    record = {
        "status": "exploratory audit; no training",
        "inputs_sha256": {n: hashlib.sha256((V2 / n).read_bytes()).hexdigest()
                          for n in ("functions.json", "label_ledger.json", "model_inputs.json")},
        "A_node_type_coverage": rp["coverage"],
        "A_mismatch_examples": rp["mismatches"],
        "B_C_D_flag_provenance_by_class_all_rows": flag_provenance(rp["per_fn"], ledger),
        "D_truncation_vs_label_evidence": truncation_vs_evidence(rp["per_fn"], ledger),
        "E_security_columns": column_stats(functions, ledger, inputs, rp["per_fn"]),
        "F_same_model_input_different_source": same_input_different_source(functions, ledger, inputs),
        "G_minimal_pairs": minimal_pairs(parser, functions, ledger),
        "H_sink_presence_in_positives": sink_presence(functions, ledger),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, default=str))
    print(json.dumps({k: v for k, v in record.items() if k not in ("G_minimal_pairs",
                                                                  "F_same_model_input_different_source")},
                     indent=1, default=str)[:12000])
    for p in record["G_minimal_pairs"]:
        print(p["exact_equal"], p["isomorphic_model_input"], p["isomorphic_without_columns_33_40"],
              p["isomorphic_node_types_only"], p["nodes"], p["column_totals_that_differ"],
              p["security_columns_a"], p["security_columns_b"], "|", p["pair"])
    print(json.dumps(record["H_sink_presence_in_positives"], indent=1))
    f = record["F_same_model_input_different_source"]
    print({k: v for k, v in f.items() if k != "examples"})


if __name__ == "__main__":
    main()
