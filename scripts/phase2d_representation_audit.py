"""Representation audit of the fgat-v3 graphs (Phase 2D).

    env -u PURECHAIN_PRIVATE_KEY PYTHONPATH=<tree-sitter overlay> \
        .venv/bin/python -B scripts/phase2d_representation_audit.py

Builds v3 graphs in memory from the benchmark sources (data/function_graphs_v2
is read, never written). Writes phase2d/representation_audit.json (refuses to
overwrite). No model is trained.

Parts:
  A  vocabulary: every kind/field validated against the grammar; kinds absent
     from the data; grammar kinds that fell back to <unk>
  B  comment invariance over every function: comments blanked, and comments
     replaced by annotation-like text
  C  rename invariance over every function: locals/parameters per function and
     state variables, functions, modifiers, events and type names per file
  D  Phase 2C minimal pairs G1-G15 (texts rebuilt and checked against
     phase2c/representation_audit.json) and additional pairs S1-S10
  E  distinct inputs and cross-label collisions under the v3 ledger
  F  version / arithmetic-context distribution and syntax-only limits
A distinguishable graph is not evidence that the vulnerability label is correct.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import graph_v3 as G  # noqa: E402

V2 = ROOT / "data" / "function_graphs_v2"
SB = ROOT / "data" / "smartbugs_curated" / "dataset"
COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)          # as Phase 2C, for G11/G12 only
ANNOTATION = b"/* <yes> <report> REENTRANCY ARITHMETIC TIME_MANIPULATION now block.timestamp call.value //bug */"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def file_graphs(source: bytes) -> list:
    ctx = G.FileContext(source)
    return [G.to_data(G.build_function(ctx, n)) for n in G.function_nodes(ctx.tree.root_node)]


def hashes(source: bytes) -> list[str]:
    return [G.model_input_hash(d) for d in file_graphs(source)]


# ----------------------------------------------------------------------------- A

def vocabulary(by_path: dict) -> dict:
    kinds, fields, unk = Counter(), Counter(), Counter()
    for path in by_path:
        ctx = G.FileContext((ROOT / path).read_bytes())
        for fn in G.function_nodes(ctx.tree.root_node):
            for n in G.build_function(ctx, fn)["nodes"]:
                kinds[n.kind] += 1
                fields[n.field or "<none>"] += 1
                if n.kind not in G.KINDS:
                    unk[n.kind] += 1
    return {"problems": G.vocabulary_problems(), "feature_dim": G.FEATURE_DIM,
            "num_kinds_incl_pad_unk_error": len(G.KINDS), "num_relations": G.NUM_RELATIONS,
            "pad_index": G.KINDS.index(G.PAD), "pad_assigned_to_nodes": kinds.get(G.PAD, 0),
            "kinds_absent_from_data": [k for k in G.GRAMMAR_KINDS if k not in kinds],
            "grammar_kinds_mapped_to_unk": dict(unk),
            "error_nodes": kinds.get(G.ERROR, 0),
            "kind_counts": dict(kinds.most_common()),
            "fields_absent_from_data": [f for f in G.FIELDS if f not in fields]}


# ----------------------------------------------------------------------------- B

def replace_comments(source: bytes, text: bytes) -> bytes:
    tree = G.parse(source)
    spans, stack = [], [tree.root_node]
    while stack:
        n = stack.pop()
        if n.type == "comment":
            spans.append((n.start_byte, n.end_byte))
            continue
        stack.extend(n.children)
    out, pos = bytearray(), 0
    for s, e in sorted(spans):
        out += source[pos:s] + text
        pos = e
    return bytes(out + source[pos:])


def comment_invariance(by_path: dict) -> dict:
    res = Counter()
    bad = []
    for path, recs in by_path.items():
        src = (ROOT / path).read_bytes()
        base = hashes(src)
        for variant, alt in (("blanked", G.blank_comments(src)),
                             ("replaced_with_annotation_text", replace_comments(src, ANNOTATION))):
            other = hashes(alt)
            if len(other) != len(base):
                res[variant + "_function_count_changed"] += 1
                bad.append({"path": path, "variant": variant})
                continue
            for r in recs:
                k = r["fn_index"]
                same = base[k] == other[k]
                res[f"{variant}_identical" if same else f"{variant}_changed"] += 1
                if not same and len(bad) < 10:
                    bad.append({"function_id": r["function_id"], "variant": variant})
    return {"functions": sum(len(v) for v in by_path.values()), "counts": dict(res), "examples": bad}


# ----------------------------------------------------------------------------- C

_KEEP = {"now", "this", "super", "throw", "_", "constant"} | G._GLOBAL_OBJECTS | G._GLOBAL_FUNCS


def rename_source(source: bytes) -> tuple[bytes, dict]:
    """Consistently rename user identifiers; member properties are left alone."""
    ctx = G.FileContext(source)
    root = ctx.tree.root_node
    file_names = set(ctx.types) | ctx.file_constants
    for c in ctx.containers.values():
        file_names |= c.state_vars | c.functions | set(c.modifiers) | c.events
    file_names -= _KEEP
    file_map = {n: f"zzf{i}" for i, n in enumerate(sorted(file_names))}
    fn_maps = []
    for k, fn in enumerate(G.function_nodes(root)):
        b = G._FunctionBuilder(ctx, fn)
        b._declarations()
        names = (b.locals | b.params | b.returns) - _KEEP
        fn_maps.append((fn.start_byte, fn.end_byte,
                        {n: f"zzl{k}_{i}" for i, n in enumerate(sorted(names))}))
    edits, stack = [], [root]
    while stack:
        n = stack.pop()
        if n.type == "comment":
            continue
        if n.type == "identifier":
            p = n.parent
            if p is not None and p.type == "member_expression" and \
                    p.child_by_field_name("property") is not None and \
                    p.child_by_field_name("property").id == n.id:
                continue
            name = G._text(n)
            new = None
            own_name = p is not None and p.type in G.FUNCTION_KINDS and \
                p.child_by_field_name("name") is not None and p.child_by_field_name("name").id == n.id
            for s, e, m in fn_maps:
                if s <= n.start_byte < e and name in m and not own_name:
                    new = m[name]
            new = new or file_map.get(name)
            if new:
                edits.append((n.start_byte, n.end_byte, new.encode()))
            continue
        stack.extend(n.children)
    out, pos = bytearray(), 0
    for s, e, t in sorted(edits):
        out += source[pos:s] + t
        pos = e
    return bytes(out + source[pos:]), {"file_names": len(file_map),
                                        "local_names": sum(len(m) for *_, m in fn_maps),
                                        "occurrences": len(edits)}


def rename_invariance(by_path: dict) -> dict:
    res, bad, stats = Counter(), [], Counter()
    for path, recs in by_path.items():
        src = (ROOT / path).read_bytes()
        alt, st = rename_source(src)
        stats.update(st)
        base, other = hashes(src), hashes(alt)
        if len(base) != len(other):
            res["function_count_changed"] += 1
            continue
        for r in recs:
            same = base[r["fn_index"]] == other[r["fn_index"]]
            res["identical" if same else "changed"] += 1
            if not same and len(bad) < 10:
                bad.append(r["function_id"])
    return {"counts": dict(res), "renamed": dict(stats), "examples": bad}


# ----------------------------------------------------------------------------- D

def function_text(path: Path, name: str) -> str:
    src = path.read_bytes()
    tree = G.parse(src)
    for n in G.function_nodes(tree.root_node):
        nm = n.child_by_field_name("name")
        if nm is not None and G._text(nm) == name:
            return G._text(n)
    raise KeyError(name)


def solidifi_marked(functions: list[dict], ledger: dict, label: int, marker: str) -> tuple:
    """Same selection rule as scripts/phase2c_representation_audit.py:solidifi_marked."""
    for f in sorted(functions, key=lambda f: f["function_id"]):
        row = ledger[f["function_id"]]
        if f["dataset"] == "solidifi" and row["status"] == "positive" and row["label"] == label:
            t = (ROOT / f["path"]).read_bytes()[f["start_byte"]:f["end_byte"]].decode("utf-8", "replace")
            if marker in t:
                src = (ROOT / f["path"]).read_text(errors="replace")
                ver = re.search(r"pragma solidity\s*[\^>=<]*\s*([0-9.]+)", src).group(1)
                return f, t, ver
    raise LookupError(marker)


def wrap(body: str, ver: str, prelude: str = "") -> bytes:
    return f"pragma solidity ^{ver};\n\ncontract C {{\n  {prelude}{body}\n}}\n".encode()


def edit(text: str, old: str, new: str) -> str:
    assert old in text, (old, text)
    return text.replace(old, new, 1)


def graph_of(source: bytes, name: str | None):
    ctx = G.FileContext(source)
    fns = G.function_nodes(ctx.tree.root_node)
    if name is not None:
        fns = [n for n in fns if n.child_by_field_name("name") is not None
               and G._text(n.child_by_field_name("name")) == name]
    assert len(fns) == 1, (name, len(fns))
    g = G.build_function(ctx, fns[0])
    return g, G.to_data(g)


def facts(g: dict) -> dict:
    out = defaultdict(Counter)
    for n in g["nodes"]:
        for k in ("operator", "builtin", "call_kind", "modifier", "arith"):
            if n.feats.get(k):
                out[k][n.feats[k]] += 1
        for w in n.feats.get("writes", ()):
            out["writes"][w] += 1
        for fl in n.feats.get("flag", ()):
            out["flag"][fl] += 1
    out["root"] = {k: (sorted(v) if isinstance(v, set) else v)
                   for k, v in g["nodes"][0].feats.items()}
    return {k: dict(v) for k, v in out.items()}


def minimal_pairs(functions: list[dict], ledger: dict) -> list[dict]:
    dao, add = SB / "reentrancy" / "simple_dao.sol", SB / "arithmetic" / "integer_overflow_add.sol"
    tc = SB / "time_manipulation" / "timed_crowdsale.sol"
    w = function_text(dao, "withdraw")
    w_clean = edit(w, "      // <yes> <report> REENTRANCY\n", "")
    call, upd = "bool res = msg.sender.call.value(amount)();", "credit[msg.sender]-=amount;"
    w_cei = edit(edit(w_clean, call, "@@CALL@@"), upd, call).replace("@@CALL@@", upd)
    r = function_text(add, "run")
    r_clean = edit(r, "        // <yes> <report> ARITHMETIC\n", "")
    s = function_text(tc, "isSaleFinished")
    s_clean = edit(s, "    // <yes> <report> TIME_MANIPULATION\n", "")
    q = function_text(dao, "queryCredit")
    send_fn = "function pay(uint amount) {\n    msg.sender.send(amount);\n  }"
    re_f, re_t, re_v = solidifi_marked(functions, ledger, 1, "//bug")
    ar_f, ar_t, ar_v = solidifi_marked(functions, ledger, 2, "// overflow bug")
    DIFF, SAME = "must_differ", "must_match"
    # (id, title, a, b, ver_a, ver_b, expectation, derived_from)
    pairs = [
        ("G1", "reentrancy: external call before vs after the balance update (CEI)",
         w_clean, w_cei, "0.4.2", "0.4.2", DIFF, dao),
        ("G2", "reentrancy: modifier nonReentrant vs onlyOwner (modifiers not defined in snippet)",
         edit(w_clean, "withdraw(uint amount)", "withdraw(uint amount) nonReentrant"),
         edit(w_clean, "withdraw(uint amount)", "withdraw(uint amount) onlyOwner"), "0.4.2", "0.4.2", DIFF, dao),
        ("G3", "reentrancy: identifier rename credit -> debt",
         w_clean, w_clean.replace("credit", "debt"), "0.4.2", "0.4.2", SAME, dao),
        ("G4", "label leakage: SmartBugs function with vs without its <yes> <report> comment",
         w, w_clean, "0.4.2", "0.4.2", SAME, dao),
        ("G5", "label leakage: timestamp function with vs without its annotation comment",
         s, s_clean, "0.4.25", "0.4.25", SAME, tc),
        ("G6", "arithmetic: count += input vs count -= input",
         r_clean, edit(r_clean, "count += input", "count -= input"), "0.4.19", "0.4.19", DIFF, add),
        ("G7", "arithmetic: count += input vs count |= input",
         r_clean, edit(r_clean, "count += input", "count |= input"), "0.4.19", "0.4.19", DIFF, add),
        ("G8", "arithmetic: identical function under ^0.4.19 vs ^0.8.0",
         r_clean, r_clean, "0.4.19", "0.8.0", DIFF, add),
        ("G9", "timestamp: block.timestamp vs block.number",
         s_clean, edit(s_clean, "block.timestamp", "block.number"), "0.4.25", "0.4.25", DIFF, tc),
        ("G10", "timestamp: block.number vs block.difficulty",
         edit(s_clean, "block.timestamp", "block.number"),
         edit(s_clean, "block.timestamp", "block.difficulty"), "0.4.25", "0.4.25", DIFF, tc),
        ("G11", "label leakage: SolidiFI reentrancy positive with vs without injected comments",
         re_t, COMMENT_RE.sub("", re_t), re_v, re_v, SAME, ROOT / re_f["path"]),
        ("G12", "label leakage: SolidiFI arithmetic positive with vs without injected comments",
         ar_t, COMMENT_RE.sub("", ar_t), ar_v, ar_v, SAME, ROOT / ar_f["path"]),
        ("G13", "timestamp: block.timestamp vs block.difficulty",
         s_clean, edit(s_clean, "block.timestamp", "block.difficulty"), "0.4.25", "0.4.25", DIFF, tc),
        ("G14", "non-semantic: getter with vs without a comment mentioning 'now'",
         q, edit(q, "return credit[to];", "// refund now - see docs\n    return credit[to];"),
         "0.4.2", "0.4.2", SAME, dao),
        ("G15", "unchecked send: send(amount) vs transfer(amount)",
         send_fn, send_fn.replace(".send(", ".transfer("), "0.4.2", "0.4.2", DIFF, dao),
    ]
    p2c = json.loads((ROOT / "phase2c" / "representation_audit.json").read_text())["G_minimal_pairs"]
    out = []
    for k, (pid, title, a, b, va, vb, expect, base) in enumerate(pairs):
        same_text = p2c[k]["a"] == a and p2c[k]["b"] == b
        ga, da = graph_of(wrap(a, va), None)
        gb, db = graph_of(wrap(b, vb), None)
        out.append(pair_record(pid, title, expect, ga, da, gb, db, str(Path(base).relative_to(ROOT)),
                               a, b, va, vb, phase2c_text_identical=same_text,
                               phase2c_v2_isomorphic=p2c[k]["isomorphic_model_input"]))
    return out


GUARD = ("bool locked;\n  modifier {name}() {{ require(!locked); locked = true; _; locked = false; }}\n  ")
ACCESS = ("address owner;\n  modifier {name}() {{ require(msg.sender == owner); _; }}\n  ")


def extra_pairs() -> list[dict]:
    DIFF, SAME = "must_differ", "must_match"
    w = ("function withdraw(uint amount) {mod} {{\n    if (credit[msg.sender] >= amount) {{\n"
         "      bool res = msg.sender.call.value(amount)();\n      credit[msg.sender] -= amount;\n    }}\n  }}")
    st = "mapping(address => uint) credit;\n  "
    run = "function run(uint256 input) public {{\n    {body}\n  }}"
    specs = [
        ("S1", "modifier defined in file: lock-pattern body vs sender-check body (same name)",
         wrap(w.format(mod="m"), "0.4.24", st + GUARD.format(name="m")),
         wrap(w.format(mod="m"), "0.4.24", st + ACCESS.format(name="m")), "withdraw", DIFF),
        ("S2", "modifier defined in file: lock body named nonReentrant vs same body named onlyOwner",
         wrap(w.format(mod="nonReentrant"), "0.4.24", st + GUARD.format(name="nonReentrant")),
         wrap(w.format(mod="onlyOwner"), "0.4.24", st + GUARD.format(name="onlyOwner")), "withdraw", SAME),
        ("S3", "state write vs local write: credit is a state mapping vs a local storage-free copy",
         wrap("function f(uint a) public { credit = a; }", "0.4.24", "uint credit;\n  "),
         wrap("function f(uint a) public { uint credit; credit = a; }", "0.4.24"), "f", DIFF),
        ("S4", "solc ^0.8.0: count += input vs unchecked { count += input; }",
         wrap(run.format(body="count += input;"), "0.8.0", "uint count = 1;\n  "),
         wrap(run.format(body="unchecked { count += input; }"), "0.8.0", "uint count = 1;\n  "), "run", DIFF),
        ("S5", "ETH addr.transfer(amount) vs ERC20 token.transfer(to, amount)",
         wrap("function f(address to, uint a) public { msg.sender.transfer(a); }", "0.4.24"),
         wrap("function f(address to, uint a) public { token.transfer(to, a); }", "0.4.24"), "f", DIFF),
        ("S6", "send result discarded vs checked by require",
         wrap("function f(uint a) public { msg.sender.send(a); }", "0.4.24"),
         wrap("function f(uint a) public { require(msg.sender.send(a)); }", "0.4.24"), "f", DIFF),
        ("S7", "pragma ^0.5.1 vs >=0.5.1 (open-ended pragma admits checked 0.8 arithmetic)",
         b"pragma solidity ^0.5.1;\ncontract C { uint c; function f(uint a) public { c += a; } }\n",
         b"pragma solidity >=0.5.1;\ncontract C { uint c; function f(uint a) public { c += a; } }\n", "f", DIFF),
        ("S8", "old-style call.value(x)() vs new-style call{value: x}(\"\") (both call_value)",
         wrap("function f(uint a) public { msg.sender.call.value(a)(\"\"); }", "0.5.0"),
         wrap("function f(uint a) public { msg.sender.call{value: a}(\"\"); }", "0.7.0"), "f", DIFF),
        ("S9", "now vs block.timestamp (aliases; encoded as distinct builtins)",
         wrap("function f() public view returns (bool) { return now > 1; }", "0.4.24"),
         wrap("function f() public view returns (bool) { return block.timestamp > 1; }", "0.4.24"), "f", DIFF),
        ("S10", "statement order without data dependence: two independent state writes swapped",
         wrap("function f(uint a, uint b) public { x = a; y = b; }", "0.4.24", "uint x; uint y;\n  "),
         wrap("function f(uint a, uint b) public { y = b; x = a; }", "0.4.24", "uint x; uint y;\n  "), "f", DIFF),
    ]
    out = []
    for pid, title, a, b, name, expect in specs:
        ga, da = graph_of(a, name)
        gb, db = graph_of(b, name)
        out.append(pair_record(pid, title, expect, ga, da, gb, db, "constructed", a.decode(), b.decode()))
    return out


def pair_record(pid, title, expect, ga, da, gb, db, base, a, b, va=None, vb=None, **extra) -> dict:
    exact = G.model_input_hash(da) == G.model_input_hash(db)
    iso = exact or G.typed_isomorphic(da, db)
    ok = iso if expect == "must_match" else not iso
    return {"id": pid, "pair": title, "expectation": expect, "passes": ok,
            "derived_from": base, "versions": [va, vb],
            "nodes": [int(da.num_nodes), int(db.num_nodes)],
            "edges": [int(da.edge_index.shape[1]), int(db.edge_index.shape[1])],
            "exact_equal": exact, "typed_isomorphic": iso,
            "differs_in": G.describe_difference(da, db) if not iso else None,
            "facts_a": facts(ga), "facts_b": facts(gb), **extra, "a": a, "b": b}


# ----------------------------------------------------------------------------- E

def collisions(by_path: dict, v3_rows: dict) -> tuple[dict, dict]:
    import networkx as nx
    per_fn, hashes_ = {}, {}
    for path, recs in by_path.items():
        ctx = G.FileContext((ROOT / path).read_bytes())
        fns = G.function_nodes(ctx.tree.root_node)
        for r in recs:
            g = G.build_function(ctx, fns[r["fn_index"]])
            d = G.to_data(g)
            gx = nx.DiGraph()
            for i, row in enumerate(d.x.numpy()):
                gx.add_node(i, f=hashlib.sha1(row.tobytes()).hexdigest())
            ms = defaultdict(list)
            for s, t, et in zip(d.edge_index[0].tolist(), d.edge_index[1].tolist(), d.edge_type.tolist()):
                ms[(s, t)].append(et)
            for (s, t), ets in ms.items():                 # parallel typed edges as one multiset label
                gx.add_edge(s, t, t=",".join(map(str, sorted(ets))))
            wl = nx.weisfeiler_lehman_graph_hash(gx, node_attr="f", edge_attr="t", iterations=4)
            hashes_[r["function_id"]] = {"exact": G.model_input_hash(d), "wl": wl}
            per_fn[r["function_id"]] = (g, d)
    def group_stats(view: str, label_of) -> dict:
        groups = defaultdict(set)
        for fid, h in hashes_.items():
            lab = label_of(fid)
            if lab is not None:
                groups[h[view]].add((fid, lab))
        mixed = {k: v for k, v in groups.items() if len({l for _, l in v}) > 1}
        per_class = defaultdict(set)
        for k, v in groups.items():
            for _, l in v:
                per_class[l].add(k)
        return {"distinct_inputs": len(groups),
                "distinct_inputs_per_label": {str(l): len(s) for l, s in sorted(per_class.items())},
                "label_mixing_inputs": len(mixed),
                "rows_in_label_mixing_inputs": sum(len(v) for v in mixed.values()),
                "label_combinations": dict(Counter(
                    "|".join(sorted({str(l) for _, l in v})) for v in mixed.values())),
                "_mixed": mixed}

    in_task = {fid for fid, r in v3_rows.items() if r["task_class"] is not None}
    v3_label = lambda fid: v3_rows[fid]["label_v3"] if fid in in_task else None  # noqa: E731
    v2_label = lambda fid: (v3_rows[fid]["v2"]["label"] if fid in in_task and  # noqa: E731
                            v3_rows[fid]["v2"]["status"] in ("positive", "negative") else None)
    role_of = lambda fid: v3_rows[fid]["role"] if fid in in_task else None  # noqa: E731
    out = {}
    for name, fn in (("v3_labels", v3_label), ("v2_labels", v2_label), ("v3_roles", role_of)):
        for view in ("exact", "wl"):
            st = group_stats(view, fn)
            mixed = st.pop("_mixed")
            if view == "wl" and name == "v3_labels":
                confirmed, examples = 0, []
                for k, v in mixed.items():
                    v = sorted(v)
                    reps = {}
                    for fid, l in v:
                        reps.setdefault(l, fid)
                    ls = list(reps)
                    iso = G.typed_isomorphic(per_fn[reps[ls[0]]][1], per_fn[reps[ls[1]]][1])
                    confirmed += iso
                    if len(examples) < 8:
                        examples.append({"labels": ls, "functions": [reps[l] for l in ls],
                                         "roles": [v3_rows[reps[l]]["role"] for l in ls],
                                         "typed_isomorphic": iso, "rows": len(v)})
                st["wl_groups_confirmed_isomorphic"] = confirmed
                st["examples"] = examples
            out[f"{name}_{view}"] = st
    return out, per_fn


# ----------------------------------------------------------------------------- F

def limits(per_fn: dict, functions: dict) -> dict:
    c = Counter()
    ver = Counter()
    for fid, (g, d) in per_fn.items():
        kinds = Counter(n.kind for n in g["nodes"])
        roles = Counter(n.feats.get("role") for n in g["nodes"])
        calls = Counter(n.feats.get("call_kind") for n in g["nodes"])
        mods = Counter(n.feats.get("modifier") for n in g["nodes"])
        ver[(g["version"]["version"], g["version"]["arith"])] += 1
        c["functions"] += 1
        c["with_assembly"] += kinds["assembly_statement"] > 0
        c["with_error_node"] += g["has_error"]
        c["with_unresolved_identifier"] += roles["unresolved"] > 0
        c["with_unresolved_call"] += calls["unresolved_call"] > 0
        c["with_external_member_call"] += calls["external_member_call"] > 0
        c["with_internal_call"] += calls["internal_call"] > 0
        c["with_modifier_by_name_only"] += (mods["reentrancy_guard_name"] + mods["access_control_name"]) > 0
        c["with_unresolved_modifier"] += mods["unresolved"] > 0
        c["with_safemath_call"] += sum(v for k, v in calls.items() if k and k.startswith("safemath_")) > 0
        c["truncated"] += g["truncated"]
    return {"counts": dict(c),
            "version_and_arith_context_by_function": {f"{a}|{b}": n for (a, b), n in sorted(ver.items())}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="phase2d/representation_audit.json")
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    functions = json.loads((V2 / "functions.json").read_text())
    ledger = {r["function_id"]: r for r in json.loads((V2 / "label_ledger.json").read_text())}
    v3_rows = {r["function_id"]: r for r in json.loads((ROOT / "phase2d" / "label_ledger_v3.json").read_text())}
    by_path = defaultdict(list)
    for f in functions:
        by_path[f["path"]].append(f)
    # position of each v2 function among the file's function nodes (located by byte span)
    for path, recs in by_path.items():
        tree = G.parse((ROOT / path).read_bytes())
        pos = {(n.start_byte, n.end_byte): i for i, n in enumerate(G.function_nodes(tree.root_node))}
        for r in recs:
            r["fn_index"] = pos[(r["start_byte"], r["end_byte"])]

    record = {"status": "exploratory audit; no training",
              "representation": G.REPRESENTATION_VERSION,
              "feature_layout": G.feature_layout(),
              "relations": [G.relation_name(r) for r in range(G.NUM_RELATIONS)],
              "inputs_sha256": {"functions.json": sha256_file(V2 / "functions.json"),
                                "label_ledger.json": sha256_file(V2 / "label_ledger.json"),
                                "label_ledger_v3.json": sha256_file(ROOT / "phase2d" / "label_ledger_v3.json"),
                                "src/graph_v3.py": sha256_file(ROOT / "src" / "graph_v3.py")}}
    print("A vocabulary"); record["A_vocabulary"] = vocabulary(by_path)
    print("B comments"); record["B_comment_invariance"] = comment_invariance(by_path)
    print("C renames"); record["C_rename_invariance"] = rename_invariance(by_path)
    print("D pairs"); record["D_minimal_pairs"] = minimal_pairs(functions, ledger) + extra_pairs()
    print("E collisions"); record["E_collisions"], per_fn = collisions(by_path, v3_rows)
    record["F_limits"] = limits(per_fn, functions)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, default=str))
    v = record["A_vocabulary"]
    print(json.dumps({k: v[k] for k in v if k != "kind_counts"}, indent=1))
    print(json.dumps(record["B_comment_invariance"]["counts"]), json.dumps(record["C_rename_invariance"]))
    for p in record["D_minimal_pairs"]:
        print(p["id"], "PASS" if p["passes"] else "FAIL", p["expectation"], p["exact_equal"],
              p["typed_isomorphic"], p["nodes"], p.get("phase2c_text_identical"),
              p.get("phase2c_v2_isomorphic"), p["differs_in"], "|", p["pair"])
    for k, s in record["E_collisions"].items():
        print(k, {x: y for x, y in s.items() if x != "examples"})
    print(json.dumps(record["F_limits"], indent=1))


if __name__ == "__main__":
    main()
