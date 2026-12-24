"""Function source text views for the E4 text/LLM baselines (PROTOCOL.md §6).

raw:        path[start_byte:end_byte]
anonymised: comments removed; every identifier that is not a Solidity keyword, elementary
            type or global built-in replaced by v1, v2, ... (first occurrence order);
            whitespace collapsed. String literals are kept.
"""
from __future__ import annotations
import json
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

KEEP = set("""
pragma solidity contract interface library is function modifier event struct enum mapping public
private internal external pure view payable constant immutable override virtual returns return if
else for while do break continue throw emit new delete using memory storage calldata anonymous
indexed constructor fallback receive try catch revert assembly let true false this super
selfdestruct suicide unchecked type abstract error
address bool string bytes byte int uint var fixed ufixed
msg sender value data sig gas block timestamp number coinbase difficulty gaslimit basefee chainid
prevrandao now tx origin gasprice blockhash gasleft keccak256 sha3 sha256 ripemd160 ecrecover
addmod mulmod require assert transfer send call delegatecall staticcall callcode balance length
push pop abi encode encodePacked encodeWithSelector encodeWithSignature decode wei gwei szabo
finney ether seconds minutes hours days weeks years code codehash max min
""".split())
for n in range(8, 257, 8):
    KEEP.update({f"int{n}", f"uint{n}"})
for n in range(1, 33):
    KEEP.add(f"bytes{n}")

TOKEN = re.compile(r'''(?P<lc>//[^\n]*)|(?P<bc>/\*.*?\*/)|(?P<str>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(?P<id>[A-Za-z_$][A-Za-z0-9_$]*)|(?P<other>\s+|.)''', re.S)


@lru_cache(maxsize=1)
def _functions() -> dict:
    return {f["function_id"]: f for f in json.loads((ROOT / "data/function_graphs_v3/functions.json").read_text())}


@lru_cache(maxsize=4096)
def _file(path: str) -> bytes:
    return (ROOT / path).read_bytes()


def raw(function_id: str) -> str:
    f = _functions()[function_id]
    return _file(f["path"])[f["start_byte"]:f["end_byte"]].decode("utf-8", "replace")


def anonymise(text: str) -> str:
    names: dict[str, str] = {}
    out = []
    for m in TOKEN.finditer(text):
        k = m.lastgroup
        t = m.group()
        if k in ("lc", "bc"):
            out.append(" ")
        elif k == "id":
            if t in KEEP:
                out.append(t)
            else:
                names.setdefault(t, f"v{len(names) + 1}")
                out.append(names[t])
        else:
            out.append(t)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def view(function_id: str, kind: str) -> str:
    t = raw(function_id)
    return t if kind == "raw" else anonymise(t)
