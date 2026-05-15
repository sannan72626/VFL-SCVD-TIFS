"""Solidity AST parser for evidence-aware GAT-based SCVD.

Tries tree-sitter-solidity first, falls back to regex-based extraction.
Outputs dicts compatible with to_pyg_data() for PyG graph construction.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import torch


class SolidityASTParser:
    IMPORTANT_NODE_TYPES = [
        "function_definition",          # 0
        "state_variable_declaration",   # 1
        "assignment_expression",        # 2
        "call_expression",              # 3
        "member_expression",            # 4
        "identifier",                   # 5
        "if_statement",                 # 6
        "for_statement",                # 7
        "require_expression",           # 8
        "emit_statement",               # 9
        "return_statement",             # 10
        "event_definition",             # 11
        "modifier_definition",          # 12
        "binary_expression",            # 13
        "unary_expression",             # 14
        "type_name",                    # 15
        "struct_declaration",           # 16
        "mapping_type",                 # 17
        "array_type",                   # 18
        "number_literal",               # 19
        "string_literal",               # 20
        "boolean_literal",              # 21
        "import_directive",             # 22
        "contract_declaration",         # 23
        "constructor_definition",       # 24
        "fallback_receive_definition",  # 25
        "assembly_statement",           # 26
        "transfer_expression",          # 27
        "send_expression",              # 28
        "selfdestruct_expression",      # 29
        "delegatecall_expression",      # 30 — used as PAD slot in feature vector
    ]
    # 30 named types occupy indices 0–29; PAD=30, OTHER=31
    NODE_TYPE_PAD = 30
    NODE_TYPE_OTHER = 31
    NODE_TYPE_DIM = 32   # one-hot vector length
    FEATURE_DIM = 33     # 32 one-hot + 1 depth-normalized

    # Hard cap: very large contracts slow everything down
    _MAX_NODES = 2000

    def __init__(self):
        self._type_to_idx: dict[str, int] = {
            t: i for i, t in enumerate(self.IMPORTANT_NODE_TYPES)
        }
        self.parser = None
        self.LANGUAGE = None
        self._backend = "fallback"

        # tree-sitter-solidity (preferred)
        try:
            import warnings
            from tree_sitter import Language, Parser
            from tree_sitter_solidity import language as _sol_lang
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                self.LANGUAGE = Language(_sol_lang())
            self.parser = Parser(self.LANGUAGE)
            self._backend = "tree_sitter_solidity"
            return
        except Exception:
            pass

        # tree-sitter-languages (secondary)
        try:
            from tree_sitter import Language, Parser
            from tree_sitter_languages import get_language
            self.LANGUAGE = get_language("solidity")
            self.parser = Parser(self.LANGUAGE)
            self._backend = "tree_sitter_languages"
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_file(self, filepath: str) -> dict | None:
        """Parse a .sol file.

        Returns None only on unrecoverable I/O error.
        On parser failure falls through to _fallback_parse.
        """
        path = Path(filepath)
        try:
            source_bytes = path.read_bytes()
        except OSError:
            return None

        if self.parser is None:
            return self._fallback_parse(filepath, source_bytes)

        try:
            tree = self.parser.parse(source_bytes)
            root = tree.root_node
            nodes: list[dict] = []
            edges: list[tuple[int, int, int]] = []
            self._traverse(root, nodes, edges, depth=0, parent_id=None)

            if not nodes:
                return self._fallback_parse(filepath, source_bytes)

            _normalize_depth(nodes)
            return {
                "nodes": nodes,
                "edges": edges,
                "parse_ok": True,
                "num_nodes": len(nodes),
                "num_edges": len(edges),
            }
        except Exception:
            return self._fallback_parse(filepath, source_bytes)

    def to_pyg_data(
        self,
        parsed: dict,
        label: int,
        vocab: dict[str, int],      # kept for interface compatibility; unused here
    ) -> "torch_geometric.data.Data":
        """Convert parsed dict → PyG Data.

        Node features x: [num_nodes, FEATURE_DIM]
          columns 0-31: one-hot node type (32 classes)
          column  32:   depth normalised to [0, 1]
        edge_index: [2, 2*num_edges]  (bidirectional parent-child)
        y: [1] label tensor
        """
        from torch_geometric.data import Data

        nodes = parsed["nodes"]
        edges = parsed["edges"]
        n = len(nodes)

        x = torch.zeros(n, self.FEATURE_DIM, dtype=torch.float)
        for i, node in enumerate(nodes):
            t_idx = self._type_to_idx.get(node["type"], self.NODE_TYPE_OTHER)
            x[i, t_idx] = 1.0
            x[i, self.NODE_TYPE_DIM] = node.get("depth_norm", 0.0)

        if edges:
            src = [e[0] for e in edges]
            dst = [e[1] for e in edges]
            edge_index = torch.tensor(
                [src + dst, dst + src], dtype=torch.long
            )
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)

        y = torch.tensor([label], dtype=torch.long)
        return Data(x=x, edge_index=edge_index, y=y)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _traverse(
        self,
        node,
        nodes: list[dict],
        edges: list[tuple[int, int, int]],
        depth: int,
        parent_id: Optional[int],
    ) -> None:
        if len(nodes) >= self._MAX_NODES:
            return

        node_id = len(nodes)
        try:
            text = (node.text or b"").decode("utf-8", errors="replace")[:64]
        except Exception:
            text = ""

        nodes.append({
            "id": node_id,
            "type": node.type,
            "text": text,
            "depth": depth,
            "depth_norm": 0.0,
        })

        if parent_id is not None:
            edges.append((parent_id, node_id, 0))  # 0 = parent_child

        for child in node.children:
            self._traverse(child, nodes, edges, depth + 1, node_id)

    def _fallback_parse(self, filepath: str, source_bytes: bytes | None = None) -> dict:
        """Regex-based fallback when tree-sitter is unavailable or fails."""
        if source_bytes is None:
            try:
                source_bytes = Path(filepath).read_bytes()
            except OSError:
                return _empty_result()

        try:
            text = source_bytes.decode("utf-8", errors="replace")
        except Exception:
            return _empty_result()

        KEYWORD_PATTERNS: list[tuple[str, str]] = [
            ("function_definition",          r"\bfunction\b"),
            ("state_variable_declaration",   r"\b(uint|int|address|bool|bytes|string)\b\s+\w+\s*;"),
            ("if_statement",                 r"\bif\s*\("),
            ("for_statement",                r"\bfor\s*\("),
            ("call_expression",              r"\.(call|delegatecall|staticcall)\s*[\(\{]"),
            ("assignment_expression",        r"\w+\s*=\s*[^=]"),
            ("require_expression",           r"\brequire\s*\("),
            ("emit_statement",               r"\bemit\s+\w+"),
            ("return_statement",             r"\breturn\b"),
            ("transfer_expression",          r"\.transfer\s*\("),
            ("send_expression",              r"\.send\s*\("),
            ("selfdestruct_expression",      r"\bselfdestruct\s*\("),
            ("assembly_statement",           r"\bassembly\s*\{"),
            ("binary_expression",            r"\b\d+\s*[\+\-\*\/]\s*\d+"),
            ("number_literal",               r"\b\d+\b"),
        ]

        nodes: list[dict] = []
        edges: list[tuple[int, int, int]] = []

        root_id = 0
        nodes.append({
            "id": root_id,
            "type": "contract_declaration",
            "text": Path(filepath).stem[:64],
            "depth": 0,
            "depth_norm": 0.0,
        })

        for node_type, pattern in KEYWORD_PATTERNS:
            for m in re.finditer(pattern, text):
                if len(nodes) >= self._MAX_NODES:
                    break
                node_id = len(nodes)
                nodes.append({
                    "id": node_id,
                    "type": node_type,
                    "text": text[m.start(): m.start() + 32].strip()[:64],
                    "depth": 1,
                    "depth_norm": 1.0,
                })
                edges.append((root_id, node_id, 0))

        return {
            "nodes": nodes,
            "edges": edges,
            "parse_ok": False,
            "num_nodes": len(nodes),
            "num_edges": len(edges),
        }


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------

def _normalize_depth(nodes: list[dict]) -> None:
    max_d = max((n["depth"] for n in nodes), default=1) or 1
    for n in nodes:
        n["depth_norm"] = n["depth"] / max_d


def _empty_result() -> dict:
    return {"nodes": [], "edges": [], "parse_ok": False, "num_nodes": 0, "num_edges": 0}


# ------------------------------------------------------------------
# Quick smoke-test
# ------------------------------------------------------------------

if __name__ == "__main__":
    ROOT = Path(__file__).parent.parent
    CURATED = ROOT / "data" / "smartbugs_curated" / "dataset"

    parser = SolidityASTParser()
    print(f"Backend: {parser._backend}\n")

    sol_files: list[Path] = []
    for cat_dir in sorted(CURATED.iterdir()):
        if not cat_dir.is_dir():
            continue
        for f in sorted(cat_dir.glob("*.sol"))[:2]:
            sol_files.append(f)
        if len(sol_files) >= 5:
            break
    sol_files = sol_files[:5]

    if not sol_files:
        print("ERROR: no .sol files found under", CURATED)
    else:
        for fp in sol_files:
            result = parser.parse_file(str(fp))
            if result is None:
                print(f"  {fp.name}: I/O failure (returned None)")
            else:
                status = "tree-sitter" if result["parse_ok"] else "FALLBACK"
                print(
                    f"  {fp.name}: "
                    f"nodes={result['num_nodes']:4d}  "
                    f"edges={result['num_edges']:4d}  "
                    f"[{status}]"
                )
