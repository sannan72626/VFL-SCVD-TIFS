"""Representation regression tests for the fgat-v3 graphs (src/graph_v3.py).

Each pair asserts only that the model input is identical / distinguishable;
a distinguishable graph is not evidence of a vulnerability label.
"""

import pytest

pytest.importorskip("tree_sitter_solidity")

from src import graph_v3 as G  # noqa: E402

WITHDRAW = """pragma solidity ^0.4.24;
contract C {
  mapping(address => uint) credit;
  function withdraw(uint amount) MOD {
    if (credit[msg.sender] >= amount) {
      FIRST
      SECOND
    }
  }
}
"""
CALL = "bool res = msg.sender.call.value(amount)();"
UPDATE = "credit[msg.sender] -= amount;"


def graph(src, name=None):
    src = src.encode() if isinstance(src, str) else src
    ctx = G.FileContext(src)
    fns = G.function_nodes(ctx.tree.root_node)
    if name is not None:
        fns = [n for n in fns if n.child_by_field_name("name") is not None
               and G._text(n.child_by_field_name("name")) == name]
    assert len(fns) == 1
    return G.to_data(G.build_function(ctx, fns[0]))


def same(a, b):
    return G.model_input_hash(a) == G.model_input_hash(b) or G.typed_isomorphic(a, b)


def withdraw(first=CALL, second=UPDATE, mod="", extra=""):
    return WITHDRAW.replace("MOD", mod).replace("FIRST", first).replace("SECOND", second) \
        .replace("contract C {", "contract C {" + extra)


def fn(body, ver="0.4.24", state=""):
    return f"pragma solidity {ver};\ncontract C {{\n  {state}\n  function f(uint a, address to) public {{ {body} }}\n}}\n"


def test_vocabulary_matches_grammar_and_pad_is_reserved():
    assert G.vocabulary_problems() == {"kinds_not_in_grammar": [], "fields_not_in_grammar": [],
                                       "duplicate_kinds": []}
    assert G.KINDS[0] == G.PAD
    d = graph(withdraw())
    assert float(d.x[:, G.OFFSETS["kind"]].sum()) == 0.0          # no node is PAD
    assert float(d.x[:, G.OFFSETS["kind"]:G.OFFSETS["kind"] + len(G.KINDS)].sum()) == d.num_nodes
    for bad in ("require_expression", "transfer_expression", "send_expression",
                "delegatecall_expression", "selfdestruct_expression", "mapping_type", "array_type"):
        assert bad not in G.KINDS


def test_comments_and_annotations_are_not_model_visible():
    plain = withdraw()
    annotated = plain.replace(CALL, "// <yes> <report> REENTRANCY\n      " + CALL + " //bug call.value now")
    annotated = annotated.replace("contract C {", "/* block.timestamp payable */ contract C { // overflow")
    assert G.model_input_hash(graph(plain)) == G.model_input_hash(graph(annotated))
    blanked = G.blank_comments(annotated.encode())
    assert G.model_input_hash(graph(blanked)) == G.model_input_hash(graph(plain))


def test_renaming_identifiers_preserves_input():
    a = withdraw()
    b = a.replace("credit", "debt").replace("amount", "x")
    assert G.model_input_hash(graph(a)) == G.model_input_hash(graph(b))


def test_cei_order_is_distinguishable():
    assert not same(graph(withdraw(CALL, UPDATE)), graph(withdraw(UPDATE, CALL)))


def test_nonreentrant_vs_onlyowner_by_name_and_by_body():
    assert not same(graph(withdraw(mod="nonReentrant")), graph(withdraw(mod="onlyOwner")))
    guard = " bool locked; modifier m() { require(!locked); locked = true; _; locked = false; }"
    access = " address owner; modifier m() { require(msg.sender == owner); _; }"
    a, b = graph(withdraw(mod="m", extra=guard), "withdraw"), graph(withdraw(mod="m", extra=access), "withdraw")
    assert not same(a, b)
    # a defined body decides, not the name
    named = graph(withdraw(mod="onlyOwner", extra=guard.replace(" m()", " onlyOwner()")), "withdraw")
    assert same(a, named)


def test_plus_assign_vs_minus_assign():
    assert not same(graph(fn("c += a;", state="uint c;")), graph(fn("c -= a;", state="uint c;")))


def test_pre_and_post_0_8_arithmetic_context():
    a, b = graph(fn("c += a;", "^0.4.24", "uint c;")), graph(fn("c += a;", "^0.8.0", "uint c;"))
    assert not same(a, b)
    unchecked = graph(fn("unchecked { c += a; }", "^0.8.0", "uint c;"))
    assert not same(b, unchecked)
    ambiguous = graph(fn("c += a;", ">=0.5.1", "uint c;"))
    assert not same(ambiguous, a) and not same(ambiguous, b)


def test_send_vs_transfer_vs_call_vs_token_transfer():
    gs = [graph(fn(b)) for b in ("msg.sender.send(a);", "msg.sender.transfer(a);",
                                 "msg.sender.call.value(a)();", "token.transfer(to, a);")]
    for i in range(len(gs)):
        for j in range(i + 1, len(gs)):
            assert not same(gs[i], gs[j]), (i, j)


def test_block_builtins_are_distinct():
    gs = [graph(fn(f"uint t = {e};")) for e in ("block.timestamp", "block.number", "block.difficulty", "now")]
    for i in range(len(gs)):
        for j in range(i + 1, len(gs)):
            assert not same(gs[i], gs[j]), (i, j)


def test_state_write_vs_local_write():
    g_state = G.build_function(*_first(fn("c = a;", state="uint c;")))
    g_local = G.build_function(*_first(fn("uint c; c = a;")))
    writes = lambda g: {w for n in g["nodes"] for w in n.feats.get("writes", ())}  # noqa: E731
    assert writes(g_state) == {"writes_state"}
    assert writes(g_local) == {"writes_local"}


def _first(src):
    ctx = G.FileContext(src.encode())
    return ctx, G.function_nodes(ctx.tree.root_node)[0]


def call_kinds(src):
    return [n.feats["call_kind"] for n in G.build_function(*_first(src))["nodes"] if "call_kind" in n.feats]


def test_call_kinds():
    assert call_kinds(fn("msg.sender.call.value(a)();")) == ["call_value", "call_option"]
    assert call_kinds(fn('msg.sender.call{value: a}("");', "^0.7.0")) == ["call_value"]
    assert call_kinds(fn('to.delegatecall("");')) == ["delegatecall"]
    assert call_kinds(fn("require(msg.sender.send(a));")) == ["require", "send"]
    assert call_kinds(fn("selfdestruct(to);")) == ["selfdestruct"]


def test_typed_edges_cover_cfg_data_and_calls():
    d = graph(withdraw())
    names = {G.relation_name(int(r)) for r in d.edge_type}
    for r in ("ast", "cfg_next", "cfg_true", "data_dep", "call_receiver", "call_value",
              "ast_rev", "data_dep_rev"):
        assert r in names
    assert not hasattr(d, "edge_attr") or d.edge_attr is None


def test_base_constructor_is_not_a_guard():
    src = """pragma solidity ^0.4.24;
contract ClockAuction { function ClockAuction(uint a) public {} }
contract S is ClockAuction { function S(uint a) public ClockAuction(a) {} }
"""
    ctx = G.FileContext(src.encode())
    fn_s = G.function_nodes(ctx.tree.root_node)[1]
    mods = [n.feats.get("modifier") for n in G.build_function(ctx, fn_s)["nodes"]
            if n.kind == "modifier_invocation"]
    assert mods == ["base_constructor"]


def test_constant_is_mutability_not_modifier():
    src = "pragma solidity ^0.4.24;\ncontract C { function g() constant returns (uint) { return now; } }\n"
    g = G.build_function(*_first(src))
    assert g["nodes"][0].feats["mutability"] == "view"
    assert not any(n.feats.get("modifier") for n in g["nodes"])


@pytest.mark.parametrize("pragma, version, arith", [
    ("^0.4.24", "0.4", "wrapping_pre_0_8"),
    (">=0.4.22 <0.6.0", "0.4", "wrapping_pre_0_8"),
    (">=0.5.1", "0.5", "ambiguous_version"),
    ("^0.8.0", "0.8+", "checked_0_8"),
    ("0.7.6", "0.7", "wrapping_pre_0_8"),
])
def test_pragma_context(pragma, version, arith):
    tree = G.parse(f"pragma solidity {pragma};\ncontract C {{}}\n".encode())
    ctx = G.version_context(G.pragma_range(tree.root_node))
    assert (ctx["version"], ctx["arith"]) == (version, arith)
    assert G.version_context(None)["arith"] == "no_pragma"
