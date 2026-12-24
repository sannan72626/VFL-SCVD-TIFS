"""Function source ranges and signatures from the tree-sitter parser (Phase 2B).

Needs the historical parser (tree-sitter 0.25.2, tree-sitter-solidity 1.2.13);
skipped where it is not installed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("tree_sitter_solidity")
pytest.importorskip("torch_geometric")

from src.ast_parser import SolidityASTParser  # noqa: E402
from src.source_registry import resolve_stem  # noqa: E402
from src.splits import graph_content_hash  # noqa: E402


@pytest.fixture(scope="module")
def tod1():
    p = SolidityASTParser()
    assert p._backend == "tree_sitter_solidity"
    return p, p.parse_functions(str(resolve_stem("solidifi_tod_buggy_1").abspath))


def test_function_range_and_signature(tod1):
    _, fns = tod1
    play = next(f for f in fns if f["function_name"] == "play_TOD13")
    assert (play["start_line"], play["end_line"]) == (143, 149)
    assert play["signature"] == "play_TOD13(bytes32)"
    assert play["contract"] == "EIP20Interface" and play["kind"] == "function_definition"
    assert not play["has_error"] and not play["truncated"]


def test_location_metadata_does_not_change_the_graph(tod1):
    p, fns = tod1
    f = fns[0]
    bare = p._extract_function_graph(p._find_function_nodes(
        p.parser.parse(resolve_stem("solidifi_tod_buggy_1").abspath.read_bytes()).root_node)[0], 0)
    assert graph_content_hash(p.to_pyg_data_function(f, 0)) == \
        graph_content_hash(p.to_pyg_data_function(bare, 0))
