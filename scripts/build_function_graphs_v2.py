"""Rebuild the function-graph dataset from explicit source identities (Phase 2B).

Every source file comes from src.source_registry.enumerate_sources(), i.e. a
(dataset, category, path) triple read from the directory tree. Nothing is
resolved from a label or a stem, no other file is substituted when a parse
fails, and no historical graph is reused: each graph is re-parsed from its
own source bytes.

Graphs are written with y = -1. Labels live only in the label ledger
(scripts/resolve_labels_v2.py), so a stored label can never disagree with the
ledger.

Output (refuses to overwrite):
  <out>/graphs/<dataset>/<category>/<file stem>/fn<index>.pt
  <out>/sources.json     one record per source file (hash, pragma, parse status)
  <out>/functions.json   one record per kept function (range, signature, hashes)
  <out>/failures.json    every source or function that produced no graph, with reason
  <out>/build_info.json  parser/interpreter versions, code hashes, counts

Run (parser versions must match the historical build, see build_info.json):
  env -u PURECHAIN_PRIVATE_KEY /home/sannan/.venv/bin/python -B \
      scripts/build_function_graphs_v2.py --out data/function_graphs_v2
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from collections import Counter
from importlib import metadata
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.ast_parser import SolidityASTParser  # noqa: E402
from src.graph_identity import canonical_model_input_hash, exact_model_input_hash  # noqa: E402
from src.provenance import sha256_file  # noqa: E402
from src.source_registry import enumerate_sources, sha256_bytes  # noqa: E402
from src.splits import graph_content_hash  # noqa: E402

MIN_FN_NODES = 3          # same threshold as data/build_function_dataset.py
UNLABELLED = -1
_PRAGMA_RE = re.compile(rb"pragma\s+solidity\s+([^;]+);")


def _versions() -> dict:
    out = {"python": platform.python_version(), "executable": sys.executable,
           "platform": platform.platform()}
    for pkg in ("tree-sitter", "tree-sitter-solidity", "torch", "torch-geometric", "numpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def build(out: Path) -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists; versioned outputs are never overwritten")
    parser = SolidityASTParser()
    if parser._backend != "tree_sitter_solidity":
        raise SystemExit(f"parser backend is {parser._backend!r}; refusing the regex fallback")

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sources, functions, failures = [], [], []
    for ref in enumerate_sources():
        raw = ref.abspath.read_bytes()
        pragma = _PRAGMA_RE.search(raw)
        src = {**ref.__dict__, "source_id": ref.source_id, "source_sha256": sha256_bytes(raw),
               "bytes": len(raw), "lines": raw.count(b"\n") + 1,
               "pragma": pragma.group(1).decode(errors="replace").strip() if pragma else None}
        tree = parser.parser.parse(raw)
        src["tree_has_error"] = bool(tree.root_node.has_error)
        fns = parser.parse_functions(str(ref.abspath))
        if not fns or any("start_line" not in f for f in fns):
            reason = "no_function_nodes" if not fns else "parser_fell_back_to_whole_contract"
            failures.append({"level": "source", "source_id": ref.source_id, "path": ref.path,
                             "reason": reason})
            sources.append({**src, "status": reason, "functions_found": 0, "functions_kept": 0})
            continue
        kept = 0
        for fn in fns:
            fid = f"{ref.source_id}#fn{fn['fn_index']}"
            ident = {"function_id": fid, "source_id": ref.source_id, "path": ref.path,
                     "fn_index": fn["fn_index"], "function_name": fn["function_name"],
                     "signature": fn["signature"], "start_line": fn["start_line"],
                     "end_line": fn["end_line"]}
            if fn["num_nodes"] < MIN_FN_NODES:
                failures.append({"level": "function", **ident, "reason": "below_min_nodes",
                                 "num_nodes": fn["num_nodes"]})
                continue
            data = parser.to_pyg_data_function(fn, UNLABELLED)
            gpath = out / "graphs" / ref.dataset / ref.category / Path(ref.path).stem / \
                f"fn{fn['fn_index']}.pt"
            gpath.parent.mkdir(parents=True, exist_ok=True)
            torch.save(data, gpath)
            functions.append({
                **ident,
                "dataset": ref.dataset, "category": ref.category, "family": ref.family,
                "source_sha256": src["source_sha256"],
                "kind": fn["kind"], "contract": fn["contract"],
                "start_byte": fn["start_byte"], "end_byte": fn["end_byte"],
                "function_text_sha256": sha256_bytes(raw[fn["start_byte"]:fn["end_byte"]]),
                "has_error": fn["has_error"], "truncated": fn["truncated"],
                "num_nodes": int(data.num_nodes), "num_edges": int(data.edge_index.shape[1]),
                "graph_path": str(gpath.relative_to(ROOT)),
                "graph_file_sha256": sha256_file(gpath),
                "content_sha256": graph_content_hash(data),
                "exact_model_input_sha256": exact_model_input_hash(data),
                "canonical_model_input_sha256": canonical_model_input_hash(data),
            })
            kept += 1
        sources.append({**src, "status": "ok", "functions_found": len(fns), "functions_kept": kept})

    def code_hash(rel: str) -> str:
        return sha256_file(ROOT / rel)

    info = {
        "dataset_version": "function_graphs_v2",
        "started_utc": started,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "environment": _versions(),
        "parser_backend": parser._backend,
        "compiler": "none: graphs come from a tree-sitter syntax parse; solc is not invoked",
        "code_sha256": {rel: code_hash(rel) for rel in (
            "src/ast_parser.py", "src/source_registry.py", "src/graph_identity.py",
            "src/splits.py", "scripts/build_function_graphs_v2.py")},
        "min_fn_nodes": MIN_FN_NODES,
        "max_fn_nodes": parser._MAX_FN_NODES,
        "stored_y": UNLABELLED,
        "counts": {
            "sources": len(sources),
            "sources_by_status": dict(Counter(s["status"] for s in sources)),
            "sources_with_tree_errors": sum(s["tree_has_error"] for s in sources),
            "functions_kept": len(functions),
            "functions_with_tree_errors": sum(f["has_error"] for f in functions),
            "functions_truncated": sum(f["truncated"] for f in functions),
            "failures_by_reason": dict(Counter(f["reason"] for f in failures)),
            "functions_by_dataset_category": dict(Counter(
                f"{f['dataset']}/{f['category']}" for f in functions)),
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in (("sources", sources), ("functions", functions), ("failures", failures),
                      ("build_info", info)):
        with open(out / f"{name}.json", "w") as f:
            json.dump(obj, f, indent=1)
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/function_graphs_v2")
    args = ap.parse_args()
    info = build(ROOT / args.out)
    print(json.dumps(info["counts"], indent=1))
