"""Phase 2G: what FunctionGATv3 sees of an imported token-callback call.

    PYTHONPATH=<tree-sitter overlay>:. env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B \
        scripts/phase2g_callback_visibility_demo.py

Builds v3 graphs (src/graph_v3.py, unchanged) for small synthetic functions that
differ only in the callee: a callback-invoking OpenZeppelin call (_safeMint,
_safeTransfer) versus its hook-free counterpart (_mint, _transfer), plus one
classic low-level call. Reports each call's call_kind and whether the model
inputs are hash-identical. The fixtures are representation probes written for
this script; they carry no vulnerability label and none is inferred. Writes
phase2g/callback_visibility_demo.json (refuses to overwrite).
"""

from __future__ import annotations

import json
from pathlib import Path

from src import graph_v3 as g

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "phase2g" / "callback_visibility_demo.json"

HEADER = ('pragma solidity ^0.8.0;\n'
          'import "@openzeppelin/contracts/token/ERC721/ERC721.sol";\n'
          'contract C is ERC721 {\n mapping(address => uint) minted; uint next;\n')
BODIES = {
    "imported_safeMint": " function f() external { _safeMint(msg.sender, next); minted[msg.sender] += 1; next++; }\n",
    "imported_mint": " function f() external { _mint(msg.sender, next); minted[msg.sender] += 1; next++; }\n",
    "imported_safeTransfer": " function f() external { _safeTransfer(address(this), msg.sender, next, \"\"); minted[msg.sender] += 1; next++; }\n",
    "imported_transfer": " function f() external { _transfer(address(this), msg.sender, next); minted[msg.sender] += 1; next++; }\n",
    "classic_call_value": " function f() external { (bool ok, ) = msg.sender.call{value: next}(\"\"); require(ok); minted[msg.sender] += 1; next++; }\n",
}


def probe(body: str) -> dict:
    src = (HEADER + body + "}\n").encode()
    ctx = g.FileContext(src)
    fn = [n for n in g.function_nodes(ctx.tree.root_node)][0]
    graph = g.build_function(ctx, fn)
    calls = [n.feats.get("call_kind") for n in graph["nodes"] if n.kind == "call_expression"]
    return {"call_kinds": calls, "unresolved_bases": ctx.has_unresolved_bases("C"),
            "model_input_hash": g.model_input_hash(g.to_data(graph)),
            "nodes": len(graph["nodes"]), "edges": len(graph["edges"])}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; refusing to overwrite")
    res = {k: probe(b) for k, b in BODIES.items()}
    res["identical_inputs"] = {
        "safeMint_vs_mint": res["imported_safeMint"]["model_input_hash"] == res["imported_mint"]["model_input_hash"],
        "safeTransfer_vs_transfer": res["imported_safeTransfer"]["model_input_hash"]
        == res["imported_transfer"]["model_input_hash"],
    }
    res["note"] = ("synthetic representation probes; no vulnerability label is assigned or inferred. "
                   "Identifier names are not encoded by v3, so a callback-invoking imported call and its "
                   "hook-free counterpart can only differ through arguments, not through the callee.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "x") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
