"""Solidity AST parser for evidence-aware GAT-based SCVD.

Supports two modes:
  1. parse_file()      — one graph per .sol file (legacy, backward-compatible)
  2. parse_functions() — one graph per function (BAST-style, higher accuracy)

Function-level mode builds Augmented AST (AAST) graphs with four edge types:
  0 = structural   (AST parent → child)
  1 = data_flow    (variable definition → use, same-name identifier linking)
  2 = control_flow (if/for/while condition → body)
  3 = call         (call_expression → callee identifier)

Node features: 41-dim
  [0:32]  — one-hot node type (32 classes)
  [32]    — depth normalised to [0, 1]
  [33]    — is_external_call  (call/send/transfer/delegatecall node)
  [34]    — is_state_write    (assignment to non-local variable)
  [35]    — uses_timestamp    (block.timestamp / now)
  [36]    — uses_blockhash    (blockhash / block.blockhash)
  [37]    — unchecked_arith   (arithmetic op, function-level flag)
  [38]    — uses_tx_origin    (tx.origin)
  [39]    — is_payable        (function marked payable, function-level)
  [40]    — fn_has_ext_call   (function contains any external call, fn-level)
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
        "delegatecall_expression",      # 30
    ]
    NODE_TYPE_PAD   = 30
    NODE_TYPE_OTHER = 31
    NODE_TYPE_DIM   = 32   # one-hot vector length
    FEATURE_DIM     = 41   # 32 one-hot + 1 depth + 8 security features

    # Security feature column indices
    SEC_EXT_CALL    = 33
    SEC_STATE_WRITE = 34
    SEC_TIMESTAMP   = 35
    SEC_BLOCKHASH   = 36
    SEC_ARITH       = 37
    SEC_TX_ORIGIN   = 38
    SEC_PAYABLE     = 39
    SEC_FN_HAS_CALL = 40

    # Function-like node types to extract
    _FN_TYPES = {
        "function_definition",
        "constructor_definition",
        "fallback_receive_definition",
        "modifier_definition",
    }

    # External call patterns
    _EXT_CALL_RE  = re.compile(r'\.(call|send|transfer|delegatecall|staticcall)\b', re.I)
    _TIMESTAMP_RE = re.compile(r'\b(block\.timestamp|now)\b')
    _BLOCKHASH_RE = re.compile(r'\b(blockhash|block\.blockhash)\b', re.I)
    _TX_ORIGIN_RE = re.compile(r'\btx\.origin\b')
    _ARITH_RE     = re.compile(r'[+\-*/%]')

    _MAX_NODES     = 2000  # per contract (legacy)
    _MAX_FN_NODES  = 500   # per function

    def __init__(self):
        self._type_to_idx: dict[str, int] = {
            t: i for i, t in enumerate(self.IMPORTANT_NODE_TYPES)
        }
        self.parser   = None
        self.LANGUAGE = None
        self._backend = "fallback"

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

        try:
            from tree_sitter import Language, Parser
            from tree_sitter_languages import get_language
            self.LANGUAGE = get_language("solidity")
            self.parser = Parser(self.LANGUAGE)
            self._backend = "tree_sitter_languages"
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Public API — legacy (one graph per file)
    # ------------------------------------------------------------------

    def parse_file(self, filepath: str) -> dict | None:
        """Parse a .sol file → one graph (backward-compatible)."""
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
            edges: list[tuple] = []
            self._traverse(root, nodes, edges, depth=0, parent_id=None)
            if not nodes:
                return self._fallback_parse(filepath, source_bytes)
            _normalize_depth(nodes)
            return {"nodes": nodes, "edges": edges, "parse_ok": True,
                    "num_nodes": len(nodes), "num_edges": len(edges)}
        except Exception:
            return self._fallback_parse(filepath, source_bytes)

    def to_pyg_data(self, parsed: dict, label: int, vocab: dict) -> "Data":
        """Convert parsed dict → PyG Data (legacy 33-dim features, no edge_attr)."""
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
            edge_index = torch.tensor([src + dst, dst + src], dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)

        return Data(x=x, edge_index=edge_index, y=torch.tensor([label], dtype=torch.long))

    # ------------------------------------------------------------------
    # Public API — function-level (BAST-style)
    # ------------------------------------------------------------------

    def parse_functions(self, filepath: str) -> list[dict]:
        """Parse a .sol file → list of per-function graph dicts.

        Returns [] on I/O error or if no functions found.
        Each dict: {nodes, edges, edge_types, security_feats,
                    parse_ok, num_nodes, num_edges, function_name, fn_index}
        """
        path = Path(filepath)
        try:
            source_bytes = path.read_bytes()
        except OSError:
            return []

        if self.parser is None:
            return self._fallback_parse_functions(filepath, source_bytes)

        try:
            tree = self.parser.parse(source_bytes)
            fn_nodes = self._find_function_nodes(tree.root_node)
            if not fn_nodes:
                return self._fallback_parse_functions(filepath, source_bytes)

            results = []
            for idx, fn_node in enumerate(fn_nodes):
                fn_dict = self._extract_function_graph(fn_node, idx)
                if fn_dict["num_nodes"] > 0:
                    # Source identity only; the graph itself is unchanged.
                    fn_dict.update(self._fn_location(fn_node),
                                   truncated=fn_dict["num_nodes"] >= self._MAX_FN_NODES)
                    results.append(fn_dict)
            return results
        except Exception:
            return self._fallback_parse_functions(filepath, source_bytes)

    def to_pyg_data_function(self, fn_parsed: dict, label: int) -> "Data":
        """Convert function-level parsed dict → PyG Data with 41-dim features + edge_attr."""
        from torch_geometric.data import Data

        nodes      = fn_parsed["nodes"]
        edges      = fn_parsed["edges"]       # list of (src, dst, edge_type)
        sec_feats  = fn_parsed["security_feats"]   # list of 8 floats per node
        n = len(nodes)

        x = torch.zeros(n, self.FEATURE_DIM, dtype=torch.float)
        for i, node in enumerate(nodes):
            t_idx = self._type_to_idx.get(node["type"], self.NODE_TYPE_OTHER)
            x[i, t_idx] = 1.0
            x[i, self.NODE_TYPE_DIM] = node.get("depth_norm", 0.0)
            # Security features (columns 33–40)
            if i < len(sec_feats):
                for j, v in enumerate(sec_feats[i]):
                    x[i, self.SEC_EXT_CALL + j] = float(v)

        if edges:
            src   = [e[0] for e in edges]
            dst   = [e[1] for e in edges]
            etype = [e[2] for e in edges]
            # bidirectional: both directions keep the same edge type
            src_bi   = src + dst
            dst_bi   = dst + src
            etype_bi = etype + etype
            edge_index = torch.tensor([src_bi, dst_bi], dtype=torch.long)
            # edge_attr: one-hot over 4 edge types
            ea = torch.zeros(len(src_bi), 4, dtype=torch.float)
            for k, et in enumerate(etype_bi):
                if 0 <= et < 4:
                    ea[k, et] = 1.0
            edge_attr = ea
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr  = torch.zeros((0, 4), dtype=torch.float)

        return Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=torch.tensor([label], dtype=torch.long),
        )

    # ------------------------------------------------------------------
    # Function extraction helpers
    # ------------------------------------------------------------------

    def _find_function_nodes(self, root) -> list:
        """DFS to collect all function-like nodes at any depth."""
        found = []
        stack = [root]
        while stack:
            node = stack.pop()
            if node.type in self._FN_TYPES:
                found.append(node)
            else:
                stack.extend(reversed(node.children))
        return found

    def _extract_function_graph(self, fn_node, fn_index: int) -> dict:
        """Build graph for a single function node."""
        nodes: list[dict] = []
        edges: list[tuple] = []   # (src, dst, edge_type)
        ts_id_to_idx: dict[int, int] = {}  # tree-sitter node id → our index

        self._traverse_fn(fn_node, nodes, edges, ts_id_to_idx,
                          depth=0, parent_id=None)
        if not nodes:
            return _empty_fn_result(fn_index)

        _normalize_depth(nodes)

        # Augmented edges
        df_edges  = self._build_data_flow_edges(nodes)
        cf_edges  = self._build_control_flow_edges(fn_node, ts_id_to_idx)
        call_edges = self._build_call_edges(nodes)

        edges.extend(df_edges)
        edges.extend(cf_edges)
        edges.extend(call_edges)

        # Security features
        fn_src = self._node_text(fn_node)
        sec_per_node = self._compute_security_features(nodes, fn_src)

        return {
            "nodes":         nodes,
            "edges":         edges,
            "security_feats": sec_per_node,
            "parse_ok":      True,
            "num_nodes":     len(nodes),
            "num_edges":     len(edges),
            "function_name": self._get_fn_name(fn_node),
            "fn_index":      fn_index,
        }

    def _traverse_fn(self, node, nodes, edges, ts_id_to_idx,
                     depth, parent_id):
        if len(nodes) >= self._MAX_FN_NODES:
            return
        node_id = len(nodes)
        ts_id_to_idx[node.id] = node_id
        try:
            text = (node.text or b"").decode("utf-8", errors="replace")[:64]
        except Exception:
            text = ""
        nodes.append({
            "id": node_id, "type": node.type,
            "text": text, "depth": depth, "depth_norm": 0.0,
            "ts_id": node.id,
        })
        if parent_id is not None:
            edges.append((parent_id, node_id, 0))  # 0 = structural
        for child in node.children:
            self._traverse_fn(child, nodes, edges, ts_id_to_idx,
                              depth + 1, node_id)

    # ------------------------------------------------------------------
    # Augmented edge builders
    # ------------------------------------------------------------------

    def _build_data_flow_edges(self, nodes: list[dict]) -> list[tuple]:
        """Simplified def-use: link same-named identifiers within the function."""
        from collections import defaultdict
        name_to_ids: dict[str, list[int]] = defaultdict(list)
        SKIP = {"", "true", "false", "this", "msg", "block", "tx",
                "address", "uint", "int", "bool", "bytes", "string",
                "if", "for", "while", "return", "require", "emit",
                "mapping", "memory", "storage", "calldata", "public",
                "private", "internal", "external", "view", "pure",
                "payable", "virtual", "override", "indexed", "event",
                "function", "modifier", "constructor"}

        for node in nodes:
            if node["type"] == "identifier":
                name = node["text"].strip()
                if name and name not in SKIP and len(name) <= 32:
                    name_to_ids[name].append(node["id"])

        edges = []
        for ids in name_to_ids.values():
            if len(ids) < 2:
                continue
            # Chain: first occurrence → each subsequent (def → uses)
            for i in range(1, len(ids)):
                edges.append((ids[0], ids[i], 1))  # 1 = data_flow
        return edges

    def _build_control_flow_edges(self, fn_node, ts_id_to_idx: dict) -> list[tuple]:
        """Add condition→body edges for if/for/while statements."""
        CF_TYPES = {"if_statement", "for_statement", "while_statement",
                    "do_while_statement"}
        edges = []
        stack = list(fn_node.children)
        while stack:
            node = stack.pop()
            if node.type in CF_TYPES:
                named = [c for c in node.children if not c.is_named or c.type not in
                         {"(", ")", "{", "}", ";", "else"}]
                if len(named) >= 2:
                    cond = named[0]
                    bodies = named[1:]
                    cond_idx = ts_id_to_idx.get(cond.id)
                    for body in bodies:
                        body_idx = ts_id_to_idx.get(body.id)
                        if cond_idx is not None and body_idx is not None:
                            edges.append((cond_idx, body_idx, 2))  # 2 = control_flow
            stack.extend(reversed(node.children))
        return edges

    def _build_call_edges(self, nodes: list[dict]) -> list[tuple]:
        """Link call_expression nodes to the nearest preceding identifier (callee)."""
        edges = []
        call_indices = [n["id"] for n in nodes
                        if n["type"] in {"call_expression", "member_expression"}
                        and self._EXT_CALL_RE.search(n["text"])]
        ident_indices = [n["id"] for n in nodes if n["type"] == "identifier"]

        for ci in call_indices:
            # Find the nearest identifier before this call node
            prev = [ii for ii in ident_indices if ii < ci]
            if prev:
                edges.append((prev[-1], ci, 3))  # 3 = call
        return edges

    # ------------------------------------------------------------------
    # Security feature computation
    # ------------------------------------------------------------------

    def _compute_security_features(
        self, nodes: list[dict], fn_src: str
    ) -> list[list[float]]:
        """Return list of 8 security feature values per node."""
        fn_has_ext_call = float(bool(self._EXT_CALL_RE.search(fn_src)))
        fn_is_payable   = float("payable" in fn_src.lower())
        fn_has_arith    = float(bool(self._ARITH_RE.search(fn_src)))

        per_node = []
        for node in nodes:
            t  = node["text"]
            tl = t.lower()
            feats = [
                float(bool(self._EXT_CALL_RE.search(tl))),   # 33 is_external_call
                float("=" in t and node["type"] == "assignment_expression"),  # 34 state_write
                float(bool(self._TIMESTAMP_RE.search(tl))),  # 35 uses_timestamp
                float(bool(self._BLOCKHASH_RE.search(tl))),  # 36 uses_blockhash
                fn_has_arith,                                  # 37 unchecked_arith (fn-level)
                float(bool(self._TX_ORIGIN_RE.search(tl))),  # 38 uses_tx_origin
                fn_is_payable,                                 # 39 is_payable (fn-level)
                fn_has_ext_call,                               # 40 fn_has_ext_call (fn-level)
            ]
            per_node.append(feats)
        return per_node

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------

    def _get_fn_name(self, fn_node) -> str:
        if fn_node.type == "constructor_definition":
            return "constructor"
        if fn_node.type == "fallback_receive_definition":
            return "fallback_receive"
        for child in fn_node.children:
            if child.type == "identifier":
                try:
                    return (child.text or b"").decode("utf-8", errors="replace")
                except Exception:
                    return "unknown"
        return fn_node.type

    _CONTAINER_TYPES = ("contract_declaration", "library_declaration", "interface_declaration")

    def _fn_location(self, fn_node) -> dict:
        """Kind, enclosing contract, signature and 1-based source range of a function node."""
        param_types = []
        for child in fn_node.children:
            if child.type == "parameter":
                t = child.child_by_field_name("type") or (child.children[0] if child.children else None)
                param_types.append(re.sub(r"\s+", " ", self._node_text(t)).strip() if t else "?")
        contract, parent = None, fn_node.parent
        while parent is not None and contract is None:
            if parent.type in self._CONTAINER_TYPES:
                ident = parent.child_by_field_name("name") or next(
                    (c for c in parent.children if c.type == "identifier"), None)
                contract = self._node_text(ident) if ident is not None else ""
            parent = parent.parent
        name = self._get_fn_name(fn_node)
        return {
            "kind":        fn_node.type,
            "contract":    contract,
            "signature":   f"{name}({','.join(param_types)})",
            "start_line":  fn_node.start_point[0] + 1,
            "end_line":    fn_node.end_point[0] + 1,
            "start_byte":  fn_node.start_byte,
            "end_byte":    fn_node.end_byte,
            "has_error":   bool(fn_node.has_error),
        }

    @staticmethod
    def _node_text(node) -> str:
        try:
            return (node.text or b"").decode("utf-8", errors="replace")
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # Fallback (regex-based, no tree-sitter)
    # ------------------------------------------------------------------

    def _traverse(self, node, nodes, edges, depth, parent_id):
        if len(nodes) >= self._MAX_NODES:
            return
        node_id = len(nodes)
        try:
            text = (node.text or b"").decode("utf-8", errors="replace")[:64]
        except Exception:
            text = ""
        nodes.append({"id": node_id, "type": node.type, "text": text,
                      "depth": depth, "depth_norm": 0.0})
        if parent_id is not None:
            edges.append((parent_id, node_id, 0))
        for child in node.children:
            self._traverse(child, nodes, edges, depth + 1, node_id)

    def _fallback_parse(self, filepath: str, source_bytes: bytes | None = None) -> dict:
        if source_bytes is None:
            try:
                source_bytes = Path(filepath).read_bytes()
            except OSError:
                return _empty_result()
        try:
            text = source_bytes.decode("utf-8", errors="replace")
        except Exception:
            return _empty_result()

        PATTERNS = [
            ("function_definition",        r"\bfunction\b"),
            ("state_variable_declaration", r"\b(uint|int|address|bool|bytes|string)\b\s+\w+\s*;"),
            ("if_statement",               r"\bif\s*\("),
            ("for_statement",              r"\bfor\s*\("),
            ("call_expression",            r"\.(call|delegatecall|staticcall)\s*[\(\{]"),
            ("assignment_expression",      r"\w+\s*=\s*[^=]"),
            ("require_expression",         r"\brequire\s*\("),
            ("emit_statement",             r"\bemit\s+\w+"),
            ("return_statement",           r"\breturn\b"),
            ("transfer_expression",        r"\.transfer\s*\("),
            ("send_expression",            r"\.send\s*\("),
            ("selfdestruct_expression",    r"\bselfdestruct\s*\("),
            ("assembly_statement",         r"\bassembly\s*\{"),
            ("binary_expression",          r"\b\d+\s*[\+\-\*\/]\s*\d+"),
            ("number_literal",             r"\b\d+\b"),
        ]
        nodes: list[dict] = []
        edges: list[tuple] = []
        root_id = 0
        nodes.append({"id": root_id, "type": "contract_declaration",
                      "text": Path(filepath).stem[:64], "depth": 0, "depth_norm": 0.0})

        for node_type, pattern in PATTERNS:
            for m in re.finditer(pattern, text):
                if len(nodes) >= self._MAX_NODES:
                    break
                node_id = len(nodes)
                nodes.append({"id": node_id, "type": node_type,
                               "text": text[m.start():m.start()+32].strip()[:64],
                               "depth": 1, "depth_norm": 1.0})
                edges.append((root_id, node_id, 0))

        return {"nodes": nodes, "edges": edges, "parse_ok": False,
                "num_nodes": len(nodes), "num_edges": len(edges)}

    def _fallback_parse_functions(
        self, filepath: str, source_bytes: bytes | None = None
    ) -> list[dict]:
        """Fallback: treat whole contract as one pseudo-function."""
        parsed = self._fallback_parse(filepath, source_bytes)
        if not parsed["nodes"]:
            return []
        parsed["security_feats"] = [[0.0] * 8] * parsed["num_nodes"]
        parsed["function_name"] = "fallback_whole_contract"
        parsed["fn_index"] = 0
        return [parsed]


# ------------------------------------------------------------------
# Module helpers
# ------------------------------------------------------------------

def _normalize_depth(nodes: list[dict]) -> None:
    max_d = max((n["depth"] for n in nodes), default=1) or 1
    for n in nodes:
        n["depth_norm"] = n["depth"] / max_d


def _empty_result() -> dict:
    return {"nodes": [], "edges": [], "parse_ok": False, "num_nodes": 0, "num_edges": 0}


def _empty_fn_result(fn_index: int) -> dict:
    return {"nodes": [], "edges": [], "security_feats": [],
            "parse_ok": False, "num_nodes": 0, "num_edges": 0,
            "function_name": "empty", "fn_index": fn_index}


# ------------------------------------------------------------------
# Smoke test
# ------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    ROOT = Path(__file__).parent.parent
    CURATED = ROOT / "data" / "smartbugs_curated" / "dataset"

    parser = SolidityASTParser()
    print(f"Backend: {parser._backend}")
    print(f"Feature dim: {parser.FEATURE_DIM}\n")

    sol_files = []
    for cat_dir in sorted(CURATED.iterdir()):
        if not cat_dir.is_dir():
            continue
        for f in sorted(cat_dir.glob("*.sol"))[:1]:
            sol_files.append((cat_dir.name, f))
        if len(sol_files) >= 4:
            break

    for cat, fp in sol_files:
        fns = parser.parse_functions(str(fp))
        print(f"  [{cat}] {fp.name}: {len(fns)} functions")
        for fn in fns[:3]:
            n_df   = sum(1 for e in fn["edges"] if e[2] == 1)
            n_cf   = sum(1 for e in fn["edges"] if e[2] == 2)
            n_call = sum(1 for e in fn["edges"] if e[2] == 3)
            has_ext = any(fn["security_feats"][i][7] > 0 for i in range(len(fn["nodes"])))
            print(f"    fn={fn['function_name']:20s}  nodes={fn['num_nodes']:3d}  "
                  f"edges={fn['num_edges']:3d}  "
                  f"df={n_df}  cf={n_cf}  call={n_call}  "
                  f"ext_call={has_ext}")
        data = parser.to_pyg_data_function(fns[0], label=1) if fns else None
        if data:
            print(f"    PyG: x={data.x.shape}  edge_index={data.edge_index.shape}"
                  f"  edge_attr={data.edge_attr.shape}  y={data.y}")
        print()
