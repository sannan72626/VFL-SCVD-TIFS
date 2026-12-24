"""FunctionGAT v3 graph representation (Phase 2D).

One directed, typed graph per function, derived only from the tree-sitter
syntax tree of the whole source file. Differences from v2 (src/ast_parser.py,
unchanged):

* No model-visible feature is computed from raw text. Comment nodes are skipped
  and nothing is read from their bytes, so comments and benchmark annotations
  (``<yes> <report>``, ``//bug``) cannot reach the model.
* Identifier names are never encoded. An identifier carries its resolved role
  (state variable, local, parameter, ...); builtins and the Solidity API
  (``block.timestamp``, ``send``, ``transfer``, ``call``) are encoded by category.
* Operators, operand positions (grammar field + named-child ordinal), literal
  buckets, call kinds, state vs local writes, modifier categories, and the
  compiler-version / checked-arithmetic context are explicit node features.
* Edges are directed and typed (AST, statement-level CFG, reaching-definition
  data dependence, call receiver, call value), each with an explicit reverse
  type. Typed edges are consumed by src/gat_model_v3.py.
* The node-kind vocabulary is validated against the grammar; PAD is reserved and
  never assigned to a real node.

Everything here is syntactic. Resolution that needs the compiler (types,
overloads, imported or cross-file inheritance, library binding, the exact solc
version) or interprocedural context (modifier bodies, callee effects) is either
approximated as documented on each feature or marked unresolved. A distinct
graph is not evidence of a vulnerability.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import numpy as np
import torch

REPRESENTATION_VERSION = "fgat-v3.0"
MAX_NODES = 1000          # named nodes per function after wrapper collapse

# ----------------------------------------------------------------------------
# Vocabularies. Index 0 of every group means "not applicable" only where the
# group says so; KINDS reserves index 0 for padding and never emits it.
# ----------------------------------------------------------------------------

PAD, UNK, ERROR = "<pad>", "<unk>", "<error>"
GRAMMAR_KINDS = (
    "function_definition", "constructor_definition", "fallback_receive_definition",
    "modifier_definition", "parameter", "return_type_definition", "visibility",
    "state_mutability", "modifier_invocation", "override_specifier", "virtual",
    "function_body", "block_statement", "unchecked", "expression_statement",
    "variable_declaration_statement", "variable_declaration", "variable_declaration_tuple",
    "if_statement", "for_statement", "while_statement", "do_while_statement",
    "break_statement", "continue_statement", "return_statement", "revert_statement",
    "revert_arguments", "emit_statement", "try_statement", "catch_clause",
    "assembly_statement", "assignment_expression", "augmented_assignment_expression",
    "binary_expression", "unary_expression", "update_expression", "ternary_expression",
    "call_expression", "call_argument", "call_struct_argument", "struct_expression",
    "struct_field_assignment", "member_expression", "array_access", "slice_access",
    "tuple_expression", "inline_array_expression", "new_expression", "type_cast_expression",
    "payable_conversion_expression", "meta_type_expression", "identifier", "number_literal",
    "number_unit", "boolean_literal", "string_literal", "hex_string_literal",
    "unicode_string_literal", "type_name", "primitive_type", "user_defined_type",
)
KINDS = (PAD, UNK, ERROR) + GRAMMAR_KINDS
# Grammar wrappers with no semantics of their own; their children attach to the
# wrapper's parent and inherit the wrapper's field.
COLLAPSED = frozenset({"expression", "statement", "parenthesized_expression"})
# Not traversed: comments, and subtrees whose content is summarised on the node.
SKIPPED = frozenset({"comment"})
LEAVES = frozenset({"boolean_literal", "string_literal", "hex_string_literal",
                    "unicode_string_literal", "assembly_statement", "visibility",
                    "state_mutability", "number_literal"})

FIELDS = (
    "<none>", "alias", "ancestor", "ancestor_arguments", "argument", "attempt", "base", "body",
    "condition", "else", "error", "from", "function", "import_name", "index", "initial",
    "key_identifier", "key_type", "left", "location", "name", "object", "operator",
    "parameters", "property", "return_type", "right", "source", "to", "type", "update",
    "value", "value_identifier", "value_type", "version_constraint", "visibility",
)
ORDINALS = 4                                  # named-child position 0,1,2,3+

OPERATORS = (
    "+", "-", "*", "/", "%", "**", "<<", ">>", ">>>", "&", "|", "^", "&&", "||",
    "==", "!=", "<", "<=", ">", ">=", "!", "~", "delete",
    "=", "+=", "-=", "*=", "/=", "%=", "|=", "&=", "^=", "<<=", ">>=", ">>>=", "++", "--",
)
ARITH_OPS = frozenset({"+", "-", "*", "/", "%", "**", "+=", "-=", "*=", "/=", "%=", "++", "--"})

ROLES = ("state_var", "local_var", "local_storage_ref", "parameter", "return_var",
         "contract_function", "modifier", "event_or_error", "type_name", "builtin",
         "member_property", "placeholder", "unresolved")

BUILTINS = (
    "block.timestamp", "now", "block.number", "block.difficulty", "block.prevrandao",
    "block.coinbase", "block.gaslimit", "block.basefee", "block.chainid", "blockhash",
    "msg.sender", "msg.value", "msg.data", "msg.sig", "msg.gas", "gasleft",
    "tx.origin", "tx.gasprice", "this", "super", ".balance", ".length", ".push", ".pop",
    "abi", "keccak256", "sha3", "sha256", "ripemd160", "ecrecover", "addmod", "mulmod",
    "selfdestruct", "suicide", "require", "assert", "revert", "throw",
)
_BLOCK_MEMBERS = {"timestamp", "number", "difficulty", "prevrandao", "coinbase",
                  "gaslimit", "basefee", "chainid"}
_GLOBAL_FUNCS = {"blockhash", "gasleft", "keccak256", "sha3", "sha256", "ripemd160",
                 "ecrecover", "addmod", "mulmod", "selfdestruct", "suicide",
                 "require", "assert", "revert"}
_GLOBAL_OBJECTS = {"msg", "block", "tx", "abi"}

CALL_KINDS = (
    "call_value", "call_plain", "delegatecall", "staticcall", "callcode",
    "send", "transfer_eth", "call_option", "selfdestruct", "require", "assert", "revert",
    "internal_call", "external_member_call", "this_call", "super_call", "contract_cast",
    "safemath_add", "safemath_sub", "safemath_mul", "safemath_div_mod",
    "hash", "ecrecover", "blockhash", "gasleft", "abi", "new_contract",
    "array_push_pop", "unresolved_call",
)
WRITES = ("writes_state", "writes_local", "writes_storage_ref", "writes_unresolved")
ARITH_SEMANTICS = ("wrapping_pre_0_8", "checked_0_8", "unchecked_block",
                   "ambiguous_version", "no_pragma", "safemath_library")
FN_KINDS = ("function", "constructor", "fallback", "receive", "modifier")
VISIBILITY = ("public", "external", "internal", "private", "default")
MUTABILITY = ("pure", "view", "payable", "nonpayable")
CONTAINERS = ("contract", "library", "interface", "free")
VERSION_MINOR = ("0.4", "0.5", "0.6", "0.7", "0.8+", "no_pragma", "unsatisfiable")
MODIFIER_CATS = ("reentrancy_guard_body", "access_control_body", "other_body",
                 "reentrancy_guard_name", "access_control_name", "unresolved",
                 "base_constructor")
LITERALS = ("zero", "one", "small", "large", "bool_true", "bool_false", "string_empty",
            "string_nonempty", "hex", "unit_currency", "unit_time")
FLAGS = ("is_declaration", "result_discarded", "transfers_value", "has_error_node")

_GROUPS = (("kind", KINDS), ("field", FIELDS), ("ordinal", tuple(range(ORDINALS))),
           ("operator", OPERATORS), ("role", ROLES), ("builtin", BUILTINS),
           ("call_kind", CALL_KINDS), ("writes", WRITES), ("arith", ARITH_SEMANTICS),
           ("fn_kind", FN_KINDS), ("visibility", VISIBILITY), ("mutability", MUTABILITY),
           ("container", CONTAINERS), ("version", VERSION_MINOR),
           ("admits", ("pre_0_8", "0_8_plus")), ("modifier", MODIFIER_CATS),
           ("literal", LITERALS), ("flag", FLAGS), ("depth", ("depth",)))
OFFSETS: dict[str, int] = {}
_o = 0
for _name, _vals in _GROUPS:
    OFFSETS[_name] = _o
    _o += len(_vals)
FEATURE_DIM = _o
del _o, _name, _vals

EDGE_TYPES = ("ast", "cfg_next", "cfg_true", "cfg_false", "cfg_back",
              "data_dep", "call_receiver", "call_value")
NUM_RELATIONS = 2 * len(EDGE_TYPES)          # each base type plus its reverse


def relation_name(r: int) -> str:
    base = EDGE_TYPES[r % len(EDGE_TYPES)]
    return base if r < len(EDGE_TYPES) else base + "_rev"


def feature_layout() -> dict:
    return {name: {"offset": OFFSETS[name], "values": [str(v) for v in vals]}
            for name, vals in _GROUPS}


# ----------------------------------------------------------------------------
# Grammar / parser
# ----------------------------------------------------------------------------

_LANG = None


def language():
    global _LANG
    if _LANG is None:
        import warnings
        from tree_sitter import Language
        from tree_sitter_solidity import language as sol
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            _LANG = Language(sol())
    return _LANG


def parse(source: bytes):
    from tree_sitter import Parser
    return Parser(language()).parse(source)


def vocabulary_problems() -> dict:
    """Vocabulary entries that are not named node kinds / fields of the grammar."""
    lang = language()
    bad_kinds = [k for k in GRAMMAR_KINDS if lang.id_for_node_kind(k, True) is None]
    bad_fields = [f for f in FIELDS[1:] if lang.field_id_for_name(f) is None]
    dup = [k for k, n in Counter(KINDS).items() if n > 1]
    return {"kinds_not_in_grammar": bad_kinds, "fields_not_in_grammar": bad_fields,
            "duplicate_kinds": dup}


def _text(node) -> str:
    return (node.text or b"").decode("utf-8", errors="replace")


def _tokens(node) -> list[str]:
    """Anonymous token types directly under ``node`` (operators, keywords)."""
    return [c.type for c in node.children if not c.is_named]


def _named(node) -> list:
    """Named children with wrappers collapsed and comments dropped."""
    out = []
    for c in node.children:
        if not c.is_named or c.type in SKIPPED:
            continue
        if c.type in COLLAPSED:
            out.extend(_named(c))
        else:
            out.append(c)
    return out


def _field_children(node) -> list[tuple[Optional[str], Any]]:
    """(field, child) for named children, with wrapper fields propagated."""
    out = []
    for i, c in enumerate(node.children):
        if not c.is_named or c.type in SKIPPED:
            continue
        f = node.field_name_for_child(i)
        if c.type in COLLAPSED:
            out.extend((f or g, d) for g, d in _field_children(c))
        else:
            out.append((f, c))
    return out


def _unwrap(node):
    while node is not None and node.type in COLLAPSED:
        kids = [c for c in node.children if c.is_named and c.type not in SKIPPED]
        node = kids[0] if len(kids) == 1 else (kids[0] if kids else None)
    return node


def _child(node, field_name):
    c = node.child_by_field_name(field_name)
    return _unwrap(c) if c is not None else None


# ----------------------------------------------------------------------------
# Compiler-version context from ``pragma solidity`` (syntax only)
# ----------------------------------------------------------------------------

_INF = (10 ** 6, 0, 0)
_VER = re.compile(r"(\^|~|>=|<=|>|<|=)?\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?")


def _interval(op: str, ver: tuple) -> tuple:
    major, minor, patch = ver
    nxt_minor = (major, minor + 1, 0) if major == 0 else (major + 1, 0, 0)
    if op in ("^", "~"):
        return ver, nxt_minor if op == "^" else (major, minor + 1, 0)
    if op == ">=":
        return ver, _INF
    if op == ">":
        return (major, minor, patch + 1), _INF
    if op == "<":
        return (0, 0, 0), ver
    if op == "<=":
        return (0, 0, 0), (major, minor, patch + 1)
    return ver, (major, minor, patch + 1)           # exact


def pragma_range(root) -> Optional[tuple]:
    """Intersection of every ``pragma solidity`` constraint in the file, as [lo, hi).

    None when the file has no solidity pragma. Alternatives joined by ``||`` are
    widened to their hull (documented approximation).
    """
    lo, hi, seen = (0, 0, 0), _INF, False
    stack = [root]
    while stack:
        n = stack.pop()
        if n.type == "solidity_pragma_token":
            seen = True
            toks = [_text(c) for c in n.children
                    if c.type in ("solidity_version", "solidity_version_comparison_operator")]
            raw = " ".join(toks)
            alts = []
            for alt in raw.split("||"):
                a_lo, a_hi = (0, 0, 0), _INF
                for m in _VER.finditer(alt):
                    ver = tuple(int(x) if x else 0 for x in m.group(2, 3, 4))
                    i_lo, i_hi = _interval(m.group(1) or "=", ver)
                    a_lo, a_hi = max(a_lo, i_lo), min(a_hi, i_hi)
                alts.append((a_lo, a_hi))
            if alts:
                lo = max(lo, min(a[0] for a in alts))
                hi = min(hi, max(a[1] for a in alts))
            continue
        stack.extend(n.children)
    return (lo, hi) if seen else None


def version_context(rng: Optional[tuple]) -> dict:
    if rng is None:
        return {"version": "no_pragma", "admits_pre_0_8": True, "admits_0_8_plus": True,
                "arith": "no_pragma"}
    lo, hi = rng
    if lo >= hi:
        return {"version": "unsatisfiable", "admits_pre_0_8": False,
                "admits_0_8_plus": False, "arith": "ambiguous_version"}
    pre, post = lo < (0, 8, 0), hi > (0, 8, 0)
    minor = "0.8+" if lo >= (0, 8, 0) else f"0.{max(4, min(lo[1], 7))}"
    arith = ("ambiguous_version" if pre and post else
             "wrapping_pre_0_8" if pre else "checked_0_8")
    return {"version": minor, "admits_pre_0_8": pre, "admits_0_8_plus": post, "arith": arith}


# ----------------------------------------------------------------------------
# File-level symbol context (in-file only; imports are not followed)
# ----------------------------------------------------------------------------

_CONTAINER_KIND = {"contract_declaration": "contract", "library_declaration": "library",
                   "interface_declaration": "interface"}
FUNCTION_KINDS = ("function_definition", "constructor_definition",
                  "fallback_receive_definition", "modifier_definition")


@dataclass
class _Container:
    node: Any
    name: str
    kind: str
    bases: list[str] = field(default_factory=list)
    state_vars: set[str] = field(default_factory=set)
    functions: set[str] = field(default_factory=set)
    modifiers: dict[str, Any] = field(default_factory=dict)
    events: set[str] = field(default_factory=set)


class FileContext:
    def __init__(self, source: bytes, tree=None):
        self.source = source
        self.tree = tree if tree is not None else parse(source)
        root = self.tree.root_node
        self.version = version_context(pragma_range(root))
        self.containers: dict[str, _Container] = {}
        self.types: set[str] = set()
        self.file_constants: set[str] = set()
        self.uses_library_for = False
        self.all_modifiers: dict[str, Any] = {}
        for n in root.children:
            if n.type in _CONTAINER_KIND:
                self._add_container(n)
            elif n.type in ("struct_declaration", "enum_declaration",
                            "user_defined_type_definition"):
                self._add_type(n)
            elif n.type == "constant_variable_declaration":
                nm = n.child_by_field_name("name")
                if nm is not None:
                    self.file_constants.add(_text(nm))
        self._lineage: dict[str, list[_Container]] = {}

    def _add_type(self, n):
        nm = n.child_by_field_name("name")
        if nm is not None:
            self.types.add(_text(nm))

    def _add_container(self, n):
        name_node = n.child_by_field_name("name")
        c = _Container(n, _text(name_node) if name_node is not None else "",
                       _CONTAINER_KIND[n.type])
        self.types.add(c.name)
        for ch in n.children:
            if ch.type == "inheritance_specifier":
                anc = ch.child_by_field_name("ancestor")
                if anc is not None:
                    c.bases.append(_text(anc).strip())
        body = n.child_by_field_name("body")
        for m in (body.children if body is not None else []):
            nm = m.child_by_field_name("name")
            name = _text(nm) if nm is not None else ""
            if m.type == "state_variable_declaration":
                c.state_vars.add(name)
            elif m.type == "function_definition":
                c.functions.add(name)
            elif m.type == "modifier_definition":
                c.modifiers[name] = m
                self.all_modifiers.setdefault(name, m)
            elif m.type in ("event_definition", "error_declaration"):
                c.events.add(name)
            elif m.type in ("struct_declaration", "enum_declaration",
                            "user_defined_type_definition"):
                self._add_type(m)
            elif m.type == "using_directive":
                self.uses_library_for = True
        self.containers.setdefault(c.name, c)

    def lineage(self, name: Optional[str]) -> list[_Container]:
        """The container and its in-file bases (depth-first, cycles ignored)."""
        if not name or name not in self.containers:
            return []
        if name not in self._lineage:
            out, seen, stack = [], set(), [name]
            while stack:
                cur = stack.pop()
                if cur in seen or cur not in self.containers:
                    continue
                seen.add(cur)
                out.append(self.containers[cur])
                stack.extend(reversed(self.containers[cur].bases))
            self._lineage[name] = out
        return self._lineage[name]

    def has_unresolved_bases(self, name: Optional[str]) -> bool:
        return any(b not in self.containers for c in self.lineage(name) for b in c.bases)


def _container_of(fn_node):
    p = fn_node.parent
    while p is not None:
        if p.type in _CONTAINER_KIND:
            nm = p.child_by_field_name("name")
            return (_text(nm) if nm is not None else ""), _CONTAINER_KIND[p.type]
        p = p.parent
    return None, "free"


def function_nodes(root) -> list:
    """Function-like nodes in the same order as SolidityASTParser._find_function_nodes."""
    found, stack = [], [root]
    while stack:
        node = stack.pop()
        if node.type in FUNCTION_KINDS:
            found.append(node)
        else:
            stack.extend(reversed(node.children))
    return found


# ----------------------------------------------------------------------------
# Modifier classification (syntactic; documented heuristics)
# ----------------------------------------------------------------------------

_GUARD_NAME = re.compile(r"reentran|mutex|noreentry|^(no|is)?lock(ed)?$", re.I)
_ACCESS_NAME = re.compile(r"^only|owner|admin|auth|role|whitelist|allowed", re.I)


def classify_modifier_body(mod_node, state_vars: set[str]) -> str:
    """Lock pattern -> reentrancy_guard; sender/origin check -> access_control.

    Guard: before the ``_`` placeholder a state variable is required/checked and
    then assigned; after it the same variable is assigned again. Access control:
    a require/if condition compares msg.sender or tx.origin. Anything else: other.
    """
    body = mod_node.child_by_field_name("body")
    if body is None:
        return "other_body"
    stmts = _named(body)
    placeholder = next((i for i, s in enumerate(stmts)
                        if s.type == "expression_statement" and
                        [_text(c) for c in _named(s)] == ["_"]), None)

    def assigned(nodes):
        out = set()
        for s in nodes:
            for n in _walk(s):
                if n.type == "assignment_expression":
                    left = _child(n, "left")
                    if left is not None and left.type == "identifier":
                        out.add(_text(left))
        return out

    def checked(nodes):
        out = set()
        for s in nodes:
            for n in _walk(s):
                if n.type == "identifier" and _text(n) in state_vars:
                    out.add(_text(n))
        return out

    if placeholder is not None:
        before, after = stmts[:placeholder], stmts[placeholder + 1:]
        lock = (checked(before) & assigned(before) & assigned(after)) & state_vars
        if lock:
            return "reentrancy_guard_body"
    for s in stmts:
        for n in _walk(s):
            if n.type == "member_expression" and _text(n).replace(" ", "") in ("msg.sender", "tx.origin"):
                return "access_control_body"
    return "other_body"


def _walk(node) -> Iterable:
    stack = [node]
    while stack:
        n = stack.pop()
        if n.type in SKIPPED:
            continue
        yield n
        stack.extend(reversed(n.children))


# ----------------------------------------------------------------------------
# Graph construction
# ----------------------------------------------------------------------------

_STATEMENTS = frozenset({
    "expression_statement", "variable_declaration_statement", "if_statement",
    "for_statement", "while_statement", "do_while_statement", "break_statement",
    "continue_statement", "return_statement", "revert_statement", "emit_statement",
    "try_statement", "assembly_statement", "block_statement"})
_LOW_LEVEL = {"call": "call_plain", "delegatecall": "delegatecall",
              "staticcall": "staticcall", "callcode": "callcode"}
_SAFEMATH = {"add": "safemath_add", "sub": "safemath_sub", "mul": "safemath_mul",
             "div": "safemath_div_mod", "mod": "safemath_div_mod"}
_UNITS_CURRENCY = {"wei", "gwei", "szabo", "finney", "ether"}


@dataclass
class _Node:
    ts: Any
    kind: str
    field: Optional[str]
    ordinal: int
    depth: int
    parent: Optional[int]
    feats: dict = field(default_factory=dict)


class _FunctionBuilder:
    def __init__(self, ctx: FileContext, fn_node):
        self.ctx, self.fn = ctx, fn_node
        self.cname, self.ckind = _container_of(fn_node)
        lineage = ctx.lineage(self.cname)
        self.state_vars = set().union(*(c.state_vars for c in lineage)) | ctx.file_constants
        self.functions = set().union(*(c.functions for c in lineage)) if lineage else set()
        self.modifiers: dict[str, Any] = {}
        for c in reversed(lineage):
            self.modifiers.update(c.modifiers)
        self.events = set().union(*(c.events for c in lineage)) if lineage else set()
        self.unresolved_bases = ctx.has_unresolved_bases(self.cname)
        self.nodes: list[_Node] = []
        self.index: dict[int, int] = {}          # ts node id -> our index
        self.edges: list[tuple[int, int, int]] = []
        self.truncated = False
        self.params: set[str] = set()
        self.returns: set[str] = set()
        self.locals: set[str] = set()
        self.storage_refs: set[str] = set()

    # -- traversal ---------------------------------------------------------
    def build(self) -> dict:
        self._declarations()
        self._visit(self.fn, None, None, 0, 0)
        for i, n in enumerate(self.nodes):
            self._features(i, n)
        self._function_context()
        self._call_edges()
        cfg_nodes = self._cfg()
        self._data_dependence(cfg_nodes)
        return self._result()

    def _visit(self, ts, field_name, parent, ordinal, depth):
        if len(self.nodes) >= MAX_NODES:
            self.truncated = True
            return
        kind = ts.type
        if ts.is_error or ts.is_missing:
            kind = ERROR
        elif kind.startswith("yul_"):
            kind = UNK
        idx = len(self.nodes)
        self.nodes.append(_Node(ts, kind, field_name, ordinal, depth, parent))
        self.index[ts.id] = idx
        if parent is not None:
            self.edges.append((parent, idx, 0))
        if ts.type in LEAVES:
            return
        for k, (f, c) in enumerate(_field_children(ts)):
            self._visit(c, f, idx, k, depth + 1)

    def _declarations(self):
        for f, c in _field_children(self.fn):
            if c.type == "parameter":
                nm = c.child_by_field_name("name")
                if nm is not None:
                    self.params.add(_text(nm))
                if "storage" in _tokens(c) and nm is not None:
                    self.storage_refs.add(_text(nm))
            elif c.type == "return_type_definition":
                for p in _named(c):
                    nm = p.child_by_field_name("name")
                    if nm is not None:
                        self.returns.add(_text(nm))
        for n in _walk(self.fn):
            if n.type in ("variable_declaration",) or (
                    n.type == "parameter" and n.parent is not None
                    and n.parent.type in ("try_statement", "catch_clause")):
                nm = n.child_by_field_name("name")
                if nm is not None:
                    self.locals.add(_text(nm))
                    if "storage" in _tokens(n):
                        self.storage_refs.add(_text(nm))

    # -- identifier resolution -----------------------------------------------
    def resolve(self, name: str) -> str:
        if name in self.storage_refs:
            return "local_storage_ref"
        if name in self.locals:
            return "local_var"
        if name in self.params:
            return "parameter"
        if name in self.returns:
            return "return_var"
        if name in self.state_vars:
            return "state_var"
        if name in self.functions:
            return "contract_function"
        if name in self.modifiers:
            return "modifier"
        if name in self.events:
            return "event_or_error"
        if name in self.ctx.types:
            return "type_name"
        if name in _GLOBAL_OBJECTS or name in _GLOBAL_FUNCS or name in (
                "now", "this", "super", "throw"):
            return "builtin"
        return "unresolved"

    def _identifier_role(self, n: _Node) -> tuple[str, bool]:
        ts, name = n.ts, _text(n.ts)
        par = self.nodes[n.parent] if n.parent is not None else None
        pk = par.kind if par else None
        if pk == "member_expression" and n.field == "property":
            return "member_property", False
        if pk == "struct_field_assignment" and n.field == "name":
            return "member_property", False
        if pk in ("user_defined_type", "type_name"):
            return "type_name", False
        if pk == "modifier_invocation":
            return ("type_name" if name in self.ctx.types else "modifier"), False
        if pk in ("emit_statement",) or (pk == "revert_statement" and n.field == "error"):
            return "event_or_error", False
        if n.field == "name" and pk in FUNCTION_KINDS:
            return ("modifier" if pk == "modifier_definition" else "contract_function"), True
        if n.field == "name" and pk in ("parameter", "variable_declaration"):
            return self.resolve(name), True
        if name == "_" and self.fn.type == "modifier_definition":
            return "placeholder", False
        return self.resolve(name), False

    # -- node features ---------------------------------------------------------
    def _features(self, i: int, n: _Node):
        f = n.feats
        ts, kind = n.ts, n.kind
        if kind == "identifier":
            role, decl = self._identifier_role(n)
            f["role"] = role
            if decl:
                f.setdefault("flag", set()).add("is_declaration")
            if role == "builtin":
                name = _text(ts)
                if name in ("now", "this", "super", "throw") or name in _GLOBAL_FUNCS:
                    f["builtin"] = name
        elif kind == "member_expression":
            b = self._member_builtin(ts)
            if b:
                f["builtin"] = b
        elif kind in ("binary_expression", "unary_expression", "assignment_expression",
                      "augmented_assignment_expression", "update_expression"):
            op = next((t for t in _tokens(ts) if t in OPERATORS), None)
            if op is not None:
                f["operator"] = op
                if op in ARITH_OPS and not (kind == "unary_expression" and op != "-"):
                    f["arith"] = self._arith_semantics(ts)
                elif kind == "unary_expression" and op == "-":
                    f["arith"] = self._arith_semantics(ts)
            if kind in ("assignment_expression", "augmented_assignment_expression",
                        "update_expression") or op == "delete":
                target = _child(ts, "left") if kind in (
                    "assignment_expression", "augmented_assignment_expression") else _child(ts, "argument")
                f["writes"] = self._write_kinds(target)
        elif kind == "call_expression":
            ck = self._call_kind(ts)
            f["call_kind"] = ck
            if ck in ("call_value", "send", "transfer_eth"):
                f.setdefault("flag", set()).add("transfers_value")
            if ck.startswith("safemath_"):
                f["arith"] = "safemath_library"
            if ck == "array_push_pop":
                callee = _child(ts, "function")
                f["writes"] = self._write_kinds(_child(callee, "object"))
            par = self.nodes[n.parent] if n.parent is not None else None
            if par is not None and par.kind == "expression_statement":
                f.setdefault("flag", set()).add("result_discarded")
        elif kind == "modifier_invocation":
            f["modifier"] = self._modifier_category(ts)
        elif kind == "number_literal":
            f["literal"] = self._number_bucket(ts)
            unit = next((c for c in ts.children if c.type == "number_unit"), None)
            if unit is not None:
                f["unit"] = "unit_currency" if _text(unit).strip() in _UNITS_CURRENCY else "unit_time"
        elif kind == "boolean_literal":
            f["literal"] = "bool_true" if any(c.type == "true" for c in ts.children) else "bool_false"
        elif kind == "string_literal":
            inner = "".join(_text(c) for c in ts.children if c.type == "string")
            f["literal"] = "string_empty" if inner.strip('"\'') == "" else "string_nonempty"
        elif kind in ("hex_string_literal",):
            f["literal"] = "hex"
        elif kind == "visibility":
            f["visibility"] = _text(ts).strip()
        elif kind == "state_mutability":
            f["mutability"] = _text(ts).strip()
        if kind == ERROR:
            f.setdefault("flag", set()).add("has_error_node")

    def _member_builtin(self, ts) -> Optional[str]:
        obj, prop = _child(ts, "object"), ts.child_by_field_name("property")
        if obj is None or prop is None:
            return None
        p = _text(prop)
        if obj.type == "identifier":
            o = _text(obj)
            if self.resolve(o) == "builtin":
                if o == "block" and p in _BLOCK_MEMBERS:
                    return f"block.{p}"
                if o == "block" and p == "blockhash":
                    return "blockhash"
                if o == "msg" and p in ("sender", "value", "data", "sig", "gas"):
                    return f"msg.{p}"
                if o == "tx" and p in ("origin", "gasprice"):
                    return f"tx.{p}"
                if o == "abi":
                    return "abi"
        if p in ("balance", "length", "push", "pop"):
            return f".{p}"
        return None

    def _arith_semantics(self, ts) -> str:
        p = ts.parent
        while p is not None and p.id != self.fn.id:
            if p.type == "block_statement" and any(c.type == "unchecked" for c in p.children):
                return "unchecked_block"
            p = p.parent
        return self.ctx.version["arith"]

    def _lvalue_roots(self, node) -> list:
        node = _unwrap(node)
        if node is None:
            return []
        if node.type == "tuple_expression":
            return [r for c in _named(node) for r in self._lvalue_roots(c)]
        while node is not None and node.type in ("array_access", "member_expression", "slice_access"):
            node = _child(node, "base" if node.type != "member_expression" else "object")
        return [node] if node is not None else []

    def _write_kinds(self, target) -> set[str]:
        out = set()
        for root in self._lvalue_roots(target):
            if root.type != "identifier":
                out.add("writes_unresolved")
                continue
            role = self.resolve(_text(root))
            out.add({"state_var": "writes_state", "local_var": "writes_local",
                     "parameter": "writes_local", "return_var": "writes_local",
                     "local_storage_ref": "writes_storage_ref"}.get(role, "writes_unresolved"))
        return out

    def _call_kind(self, ts) -> str:
        callee = _child(ts, "function")
        if callee is None:
            return "unresolved_call"
        if callee.type == "new_expression":
            return "new_contract"
        if callee.type == "struct_expression":            # x.call{value: v}(...)
            inner = _child(callee, "type")
            base = self._call_kind_of_member(inner, len(_named_args(ts)))
            has_value = any(c.type == "struct_field_assignment" and
                            _text(c.child_by_field_name("name")) == "value"
                            for c in _named(callee))
            return "call_value" if base == "call_plain" and has_value else base
        if callee.type == "call_expression":              # x.call.value(v)(...) / .gas(g)
            opts, cur = [], callee
            while cur is not None and cur.type == "call_expression":
                m = _child(cur, "function")
                if m is None or m.type != "member_expression":
                    break
                opts.append(_text(m.child_by_field_name("property")))
                cur = _child(m, "object")
            if opts and set(opts) <= {"value", "gas"} and cur is not None:
                base = self._call_kind_of_member(cur, len(_named_args(ts)))
                return "call_value" if base == "call_plain" and "value" in opts else base
            return "unresolved_call"
        if callee.type == "member_expression":
            # the option setter itself: x.call.value(v) / x.call.gas(g)
            prop = _text(callee.child_by_field_name("property"))
            obj = _child(callee, "object")
            if prop in ("value", "gas") and obj is not None and obj.type == "member_expression" \
                    and _text(obj.child_by_field_name("property")) in _LOW_LEVEL:
                return "call_option"
            return self._call_kind_of_member(callee, len(_named_args(ts)))
        if callee.type == "identifier":
            name = _text(callee)
            role = self.resolve(name)
            if role == "builtin":
                if name in ("selfdestruct", "suicide"):
                    return "selfdestruct"
                if name in ("require", "assert", "revert"):
                    return name
                if name in ("keccak256", "sha3", "sha256", "ripemd160"):
                    return "hash"
                if name in ("ecrecover", "blockhash", "gasleft"):
                    return name
                return "unresolved_call"
            if role == "type_name":
                return "contract_cast"
            if role in ("contract_function",):
                return "internal_call"
            return "unresolved_call"
        if callee.type in ("primitive_type", "type_name", "type_cast_expression"):
            return "contract_cast"
        return "unresolved_call"

    def _call_kind_of_member(self, member, nargs: int) -> str:
        if member is None or member.type != "member_expression":
            return "unresolved_call"
        prop = _text(member.child_by_field_name("property"))
        obj = _child(member, "object")
        if prop in _LOW_LEVEL:
            return _LOW_LEVEL[prop]
        if prop == "send" and nargs == 1:
            return "send"
        if prop == "transfer" and nargs == 1:
            return "transfer_eth"
        if prop in ("push", "pop"):
            return "array_push_pop"
        if obj is not None and obj.type == "identifier":
            o = _text(obj)
            if o == "this":
                return "this_call"
            if o == "super":
                return "super_call"
            if o == "abi" and self.resolve(o) == "builtin":
                return "abi"
        if prop in _SAFEMATH and nargs == 1 and self.ctx.uses_library_for:
            return _SAFEMATH[prop]
        return "external_member_call"

    def _modifier_category(self, ts) -> str:
        ident = next((c for c in _named(ts) if c.type == "identifier"), None)
        name = _text(ident) if ident is not None else ""
        if name in self.ctx.types:
            # base-constructor call; pre-0.5 constructors are function_definitions
            return "base_constructor"
        body = self.modifiers.get(name) or self.ctx.all_modifiers.get(name)
        if body is not None:
            owner, _ = _container_of(body)
            svars = set().union(*(c.state_vars for c in self.ctx.lineage(owner))) or self.state_vars
            return classify_modifier_body(body, svars)
        if _GUARD_NAME.search(name):
            return "reentrancy_guard_name"
        if _ACCESS_NAME.search(name):
            return "access_control_name"
        return "unresolved"

    @staticmethod
    def _number_bucket(ts) -> str:
        raw = "".join(_text(c) for c in ts.children if c.type != "number_unit") or _text(ts)
        raw = raw.strip().split()[0] if raw.strip() else "0"
        try:
            v = int(raw.replace("_", ""), 0) if raw.lower().startswith("0x") else float(raw.replace("_", ""))
        except ValueError:
            return "large"
        return "zero" if v == 0 else "one" if v == 1 else "small" if abs(v) <= 256 else "large"

    def _function_context(self):
        root = self.nodes[0].feats
        t = self.fn.type
        toks = _tokens(self.fn)
        if t == "constructor_definition":
            root["fn_kind"] = "constructor"
        elif t == "modifier_definition":
            root["fn_kind"] = "modifier"
        elif t == "fallback_receive_definition":
            root["fn_kind"] = "receive" if "receive" in toks else "fallback"
        else:
            root["fn_kind"] = "function"
        vis = next((_text(c).strip() for c in _named(self.fn) if c.type == "visibility"), "default")
        root["visibility"] = vis if vis in VISIBILITY else "default"
        mut = next((_text(c).strip() for c in _named(self.fn) if c.type == "state_mutability"), None)
        if mut is None and any(c.type == "modifier_invocation" and _text(c).strip() == "constant"
                               for c in _named(self.fn)):
            mut = "view"                          # solc 0.4 `constant` (parsed as a modifier)
        root["mutability"] = {"constant": "view"}.get(mut, mut) if mut in (
            "pure", "view", "payable", "constant") else "nonpayable"
        root["container"] = self.ckind
        root["version"] = self.ctx.version["version"]
        root["admits"] = {k for k, v in (("pre_0_8", self.ctx.version["admits_pre_0_8"]),
                                         ("0_8_plus", self.ctx.version["admits_0_8_plus"])) if v}
        # `constant` in 0.4 is a mutability keyword, not a modifier
        for n in self.nodes:
            if n.kind == "modifier_invocation" and _text(n.ts).strip() == "constant":
                n.feats.pop("modifier", None)

    # -- call edges ------------------------------------------------------------
    def _call_edges(self):
        for i, n in enumerate(self.nodes):
            if n.kind != "call_expression":
                continue
            ck = n.feats.get("call_kind")
            if ck in ("call_option",):
                continue
            recv, value = self._receiver_and_value(n.ts, ck)
            for node, et in ((recv, 6), (value, 7)):
                j = self.index.get(node.id) if node is not None else None
                if j is not None:
                    self.edges.append((j, i, et))

    def _receiver_and_value(self, ts, ck):
        callee = _child(ts, "function")
        value = None
        if callee is not None and callee.type == "struct_expression":
            for c in _named(callee):
                if c.type == "struct_field_assignment" and _text(c.child_by_field_name("name")) == "value":
                    value = _child(c, "value")
            callee = _child(callee, "type")
        while callee is not None and callee.type == "call_expression":
            m = _child(callee, "function")
            if m is not None and m.type == "member_expression" and \
                    _text(m.child_by_field_name("property")) == "value":
                args = _named_args(callee)
                value = args[0] if args else value
            callee = _child(m, "object") if m is not None and m.type == "member_expression" else None
        if ck in ("send", "transfer_eth"):
            args = _named_args(ts)
            value = args[0] if args else None
        recv = _child(callee, "object") if callee is not None and callee.type == "member_expression" else None
        return recv, value

    # -- control flow ------------------------------------------------------------
    def _cfg(self) -> list[int]:
        """Statement-level intraprocedural CFG; returns its node indices.

        Entry is the function node; modifier invocations run in source order
        before the body. require/assert are not modelled as branches; return,
        revert and throw end a path.
        """
        cfg_nodes = [0]
        preds = [(0, 1)]
        for c in _named(self.fn):
            if c.type == "modifier_invocation" and c.id in self.index and \
                    "modifier" in self.nodes[self.index[c.id]].feats:
                j = self.index[c.id]
                self._connect(preds, j)
                cfg_nodes.append(j)
                preds = [(j, 1)]
        body = self.fn.child_by_field_name("body")
        if body is not None:
            self._seq(_named(body), preds, cfg_nodes, [])
        return cfg_nodes

    def _connect(self, preds, j):
        for (p, et) in preds:
            self.edges.append((p, j, et))

    def _seq(self, stmts, preds, cfg_nodes, loops):
        for s in stmts:
            if not preds:
                break
            preds = self._stmt(s, preds, cfg_nodes, loops)
        return preds

    def _stmt(self, s, preds, cfg_nodes, loops):
        t = s.type
        if t == "block_statement":
            return self._seq([c for c in _named(s) if c.type != "unchecked"], preds, cfg_nodes, loops)
        j = self.index.get(s.id)
        if j is None:                                # truncated away
            return preds
        self._connect(preds, j)
        cfg_nodes.append(j)
        if t == "if_statement":
            bodies = [c for f, c in _field_children(s) if f == "body"]
            out = self._seq([bodies[0]], [(j, 2)], cfg_nodes, loops) if bodies else []
            if len(bodies) > 1:
                out += self._seq([bodies[1]], [(j, 3)], cfg_nodes, loops)
            else:
                out += [(j, 3)]
            return out
        if t in ("for_statement", "while_statement"):
            loop = {"head": j, "breaks": []}
            body = _child(s, "body")
            ends = self._seq([body], [(j, 2)], cfg_nodes, loops + [loop]) if body is not None else []
            for (p, _) in ends:
                self.edges.append((p, j, 4))
            return [(j, 3)] + loop["breaks"]
        if t == "do_while_statement":
            loop = {"head": j, "breaks": []}
            body = _child(s, "body")
            ends = self._seq([body], [(j, 1)], cfg_nodes, loops + [loop]) if body is not None else []
            for (p, _) in ends:
                self.edges.append((p, j, 4))
            return [(j, 3)] + loop["breaks"]
        if t == "try_statement":
            out = []
            body = s.child_by_field_name("body")
            if body is not None:
                out += self._seq([body], [(j, 2)], cfg_nodes, loops)
            for c in _named(s):
                if c.type == "catch_clause":
                    cb = c.child_by_field_name("body")
                    if cb is not None:
                        out += self._seq([cb], [(j, 3)], cfg_nodes, loops)
            return out
        if t in ("return_statement", "revert_statement"):
            return []
        if t == "break_statement":
            if loops:
                loops[-1]["breaks"].append((j, 1))
            return []
        if t == "continue_statement":
            if loops:
                self.edges.append((j, loops[-1]["head"], 4))
            return []
        if t == "expression_statement":
            inner = _named(s)
            if len(inner) == 1 and inner[0].type == "identifier" and _text(inner[0]) == "throw":
                return []
            if len(inner) == 1 and inner[0].type == "call_expression" and \
                    self.nodes[self.index.get(inner[0].id, j)].feats.get("call_kind") in ("revert", "selfdestruct"):
                return []
        return [(j, 1)]

    # -- data dependence (reaching definitions over the CFG) ----------------------
    def _own_parts(self, j: int) -> list:
        ts = self.nodes[j].ts
        t = ts.type
        if j == 0 or t == "modifier_invocation":
            return [c for c in _named(ts) if t == "modifier_invocation"]
        if t == "if_statement" or t in ("while_statement", "do_while_statement"):
            c = _child(ts, "condition")
            return [c] if c is not None else []
        if t == "for_statement":
            return [c for c in (_child(ts, "initial"), _child(ts, "condition"), _child(ts, "update"))
                    if c is not None]
        if t == "try_statement":
            return [c for c in (_child(ts, "attempt"),) if c is not None] + \
                [c for c in _named(ts) if c.type == "parameter"]
        return [ts]

    def _var_key(self, name: str) -> Optional[tuple]:
        role = self.resolve(name)
        if role in ("local_var", "local_storage_ref", "parameter", "return_var"):
            return ("L", name)
        if role == "state_var":
            return ("S", name)
        return None

    def _defs_uses(self, j: int):
        defs, uses, strong = [], [], set()
        excluded: set[int] = set()
        for part in self._own_parts(j):
            for n in _walk(part):
                if n.type in _STATEMENTS and n.id != part.id and n.type != "expression_statement":
                    continue
                k = self.index.get(n.id)
                if k is None:
                    continue
                kind = n.type
                if kind in ("assignment_expression", "augmented_assignment_expression",
                            "update_expression") or (kind == "unary_expression" and "delete" in _tokens(n)):
                    target = _child(n, "left") if "assignment" in kind else _child(n, "argument")
                    whole = _unwrap(target)
                    for root in self._lvalue_roots(target):
                        if root.type != "identifier":
                            continue
                        key = self._var_key(_text(root))
                        if key is None:
                            continue
                        defs.append((key, k))
                        if whole is not None and whole.id == root.id:
                            strong.add(key)
                            if kind == "assignment_expression":
                                excluded.add(root.id)
                elif kind in ("variable_declaration", "parameter"):
                    nm = n.child_by_field_name("name")
                    if nm is not None:
                        key = self._var_key(_text(nm))
                        if key is not None:
                            defs.append((key, k))
                            strong.add(key)
                            excluded.add(nm.id)
                elif kind == "call_expression" and self.nodes[k].feats.get("call_kind") == "array_push_pop":
                    obj = _child(_child(n, "function"), "object")
                    for root in self._lvalue_roots(obj):
                        if root.type == "identifier" and self._var_key(_text(root)):
                            defs.append((self._var_key(_text(root)), k))
        for part in self._own_parts(j):
            for n in _walk(part):
                if n.type != "identifier" or n.id in excluded:
                    continue
                k = self.index.get(n.id)
                if k is None or self.nodes[k].feats.get("role") in ("member_property", None):
                    continue
                if "is_declaration" in self.nodes[k].feats.get("flag", ()):
                    continue
                key = self._var_key(_text(n))
                if key is not None:
                    uses.append((key, k))
        return defs, uses, strong

    def _data_dependence(self, cfg_nodes: list[int]):
        succ = defaultdict(set)
        cfg_set = set(cfg_nodes)
        for s, d, et in self.edges:
            if 1 <= et <= 4 and s in cfg_set and d in cfg_set:
                succ[s].add(d)
        info = {j: self._defs_uses(j) for j in cfg_nodes}
        # parameters are defined at entry
        entry_defs = []
        for c in _named(self.fn):
            if c.type == "parameter" and c.id in self.index:
                nm = c.child_by_field_name("name")
                if nm is not None:
                    entry_defs.append((("L", _text(nm)), self.index[c.id]))
        d0, u0, s0 = info[0]
        info[0] = (d0 + entry_defs, u0, s0 | {k for k, _ in entry_defs})
        IN = {j: set() for j in cfg_nodes}
        OUT = {j: set() for j in cfg_nodes}
        changed = True
        preds = defaultdict(set)
        for s, ds in succ.items():
            for d in ds:
                preds[d].add(s)
        while changed:
            changed = False
            for j in cfg_nodes:
                inn = set().union(*(OUT[p] for p in preds[j])) if preds[j] else set()
                defs, _, strong = info[j]
                out = {d for d in inn if d[0] not in strong} | set(defs)
                if inn != IN[j] or out != OUT[j]:
                    IN[j], OUT[j], changed = inn, out, True
        seen = set()
        for j in cfg_nodes:
            _, uses, _ = info[j]
            for key, u in uses:
                for (dk, dnode) in IN[j]:
                    if dk == key and (dnode, u) not in seen and dnode != u:
                        seen.add((dnode, u))
                        self.edges.append((dnode, u, 5))

    # -- output ---------------------------------------------------------------
    def _result(self) -> dict:
        n_types = len(EDGE_TYPES)
        edges = sorted(set(self.edges))
        typed = [(s, d, t) for s, d, t in edges] + [(d, s, t + n_types) for s, d, t in edges]
        return {"nodes": self.nodes, "edges": typed, "truncated": self.truncated,
                "has_error": bool(self.fn.has_error)}


def _named_args(call_ts) -> list:
    return [_unwrap(a) for c in _named(call_ts) if c.type == "call_argument"
            for a in _named(c)][:8] if call_ts is not None else []


# ----------------------------------------------------------------------------
# Tensorisation and identity
# ----------------------------------------------------------------------------

def _one_hot_index(group: str, value) -> int:
    vals = dict(_GROUPS)[group]
    return OFFSETS[group] + vals.index(value)


def node_matrix(nodes: list[_Node]) -> np.ndarray:
    x = np.zeros((len(nodes), FEATURE_DIM), dtype=np.float32)
    for i, n in enumerate(nodes):
        kind = n.kind if n.kind in KINDS else UNK
        x[i, _one_hot_index("kind", kind)] = 1.0
        fld = n.field if n.field in FIELDS else "<none>"
        x[i, _one_hot_index("field", fld)] = 1.0
        x[i, OFFSETS["ordinal"] + min(n.ordinal, ORDINALS - 1)] = 1.0
        x[i, OFFSETS["depth"]] = min(n.depth, 32) / 32.0
        f = n.feats
        for group in ("operator", "role", "builtin", "call_kind", "arith", "fn_kind",
                      "visibility", "mutability", "container", "version", "modifier"):
            if f.get(group) is not None:
                x[i, _one_hot_index(group, f[group])] = 1.0
        for group in ("writes", "admits", "flag"):
            for v in f.get(group, ()):
                x[i, _one_hot_index(group, v)] = 1.0
        for key in ("literal", "unit"):
            if f.get(key) is not None:
                x[i, _one_hot_index("literal", f[key])] = 1.0
    return x


def to_data(graph: dict, label: int = -1):
    from torch_geometric.data import Data
    x = torch.from_numpy(node_matrix(graph["nodes"]))
    if graph["edges"]:
        e = torch.tensor(graph["edges"], dtype=torch.long)
        edge_index, edge_type = e[:, :2].t().contiguous(), e[:, 2].contiguous()
    else:
        edge_index, edge_type = torch.zeros((2, 0), dtype=torch.long), torch.zeros(0, dtype=torch.long)
    return Data(x=x, edge_index=edge_index, edge_type=edge_type,
                y=torch.tensor([label], dtype=torch.long))


def model_input_hash(data) -> str:
    """sha256 of x plus the sorted multiset of typed edges (the v3 model input)."""
    x = data.x.detach().cpu().contiguous().numpy()
    e = torch.cat([data.edge_type.view(1, -1), data.edge_index], 0).cpu().numpy()
    order = np.lexsort((e[2], e[1], e[0])) if e.size else np.zeros(0, dtype=np.int64)
    h = hashlib.sha256()
    h.update(f"{REPRESENTATION_VERSION}|x|{x.dtype}|{x.shape}|".encode())
    h.update(x.tobytes())
    h.update(np.ascontiguousarray(e[:, order]).astype(np.int64).tobytes())
    return h.hexdigest()


def typed_isomorphic(a, b) -> bool:
    import networkx as nx
    from networkx.algorithms.isomorphism import DiGraphMatcher

    def to_nx(d):
        g = nx.DiGraph()
        for i, row in enumerate(d.x.numpy()):
            g.add_node(i, f=row.tobytes())
        ms = defaultdict(Counter)
        for s, t, r in zip(d.edge_index[0].tolist(), d.edge_index[1].tolist(), d.edge_type.tolist()):
            ms[(s, t)][r] += 1
        for (s, t), c in ms.items():
            g.add_edge(s, t, m=tuple(sorted(c.items())))
        return g

    ga, gb = to_nx(a), to_nx(b)
    if (ga.number_of_nodes(), ga.number_of_edges()) != (gb.number_of_nodes(), gb.number_of_edges()):
        return False
    return DiGraphMatcher(ga, gb, node_match=lambda p, q: p["f"] == q["f"],
                          edge_match=lambda p, q: p["m"] == q["m"]).is_isomorphic()


def describe_difference(a, b) -> dict:
    """Feature groups and edge types whose totals differ (a coarse explanation)."""
    sa, sb = a.x.sum(0), b.x.sum(0)
    groups = sorted({name for name, vals in _GROUPS
                     for k in range(len(vals))
                     if float(sa[OFFSETS[name] + k]) != float(sb[OFFSETS[name] + k])})
    ca, cb = Counter(a.edge_type.tolist()), Counter(b.edge_type.tolist())
    rels = sorted(relation_name(r) for r in set(ca) | set(cb) if ca[r] != cb[r])
    return {"feature_groups": groups, "edge_types": rels}


# ----------------------------------------------------------------------------
# Public entry points
# ----------------------------------------------------------------------------

def build_function(ctx: FileContext, fn_node) -> dict:
    g = _FunctionBuilder(ctx, fn_node).build()
    nm = fn_node.child_by_field_name("name")
    g.update(start_byte=fn_node.start_byte, end_byte=fn_node.end_byte,
             function_name=_text(nm) if nm is not None else fn_node.type,
             version=ctx.version)
    return g


def build_file(source: bytes) -> list[dict]:
    ctx = FileContext(source)
    return [build_function(ctx, fn) for fn in function_nodes(ctx.tree.root_node)]


def blank_comments(source: bytes) -> bytes:
    """Replace every comment node's bytes with spaces (newlines kept), via the parser."""
    tree = parse(source)
    buf = bytearray(source)
    stack = [tree.root_node]
    while stack:
        n = stack.pop()
        if n.type == "comment":
            for k in range(n.start_byte, n.end_byte):
                if buf[k] not in (0x0A, 0x0D):
                    buf[k] = 0x20
            continue
        stack.extend(n.children)
    return bytes(buf)
