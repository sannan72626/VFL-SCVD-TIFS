"""E8d (iotj_experiments/PROTOCOL_E8.md section 6): write the pre-specified patches.

For every reentrancy or arithmetic positive in the frozen test split, writes a copy of
the source file with only that function edited:
  * reentrancy: checks-effects-interactions (state update moved before the external call);
  * arithmetic: an explicit require() guard immediately before the operation.
Written before the E8a model exists. Each edit is an exact string replacement that must
match once. The patched function's byte range is located with tree-sitter and recorded
in iotj_experiments/e8/patches/manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
OUT = os.path.join(REPO, "iotj_experiments/e8/patches")

PATCHES = {
    "smartbugs_curated/reentrancy/etherstore.sol#fn1": (
        "reentrancy_cei",
        """        // <yes> <report> REENTRANCY
        require(msg.sender.call.value(_weiToWithdraw)());
        balances[msg.sender] -= _weiToWithdraw;
        lastWithdrawTime[msg.sender] = now;
    }""",
        """        balances[msg.sender] -= _weiToWithdraw;
        lastWithdrawTime[msg.sender] = now;
        // <yes> <report> REENTRANCY
        require(msg.sender.call.value(_weiToWithdraw)());
    }"""),
    "solidifi/Re-entrancy/buggy_19.sol#fn27": (
        "reentrancy_cei",
        """        require(not_called_re_ent20);
        if( ! (msg.sender.send(1 ether) ) ){
            revert();
        }
        not_called_re_ent20 = false;
    }""",
        """        require(not_called_re_ent20);
        not_called_re_ent20 = false;
        if( ! (msg.sender.send(1 ether) ) ){
            revert();
        }
    }"""),
    "solidifi/Re-entrancy/buggy_19.sol#fn31": (
        "reentrancy_cei",
        """        require(msg.sender.send(_weiToWithdraw));  //bug
        balances_re_ent38[msg.sender] -= _weiToWithdraw;
    }""",
        """        balances_re_ent38[msg.sender] -= _weiToWithdraw;
        require(msg.sender.send(_weiToWithdraw));  //bug
    }"""),
    "solidifi/Overflow-Underflow/buggy_19.sol#fn14": (
        "arithmetic_require_guard",
        """        lockTime_intou17[msg.sender] += _secondsToIncrease;  //overflow""",
        """        require(lockTime_intou17[msg.sender] + _secondsToIncrease >= lockTime_intou17[msg.sender]);
        lockTime_intou17[msg.sender] += _secondsToIncrease;  //overflow"""),
    "solidifi/Overflow-Underflow/buggy_19.sol#fn20": (
        "arithmetic_require_guard",
        """    uint8 vundflw =0;
    vundflw = vundflw -10;   // underflow bug""",
        """    uint8 vundflw =0;
    require(vundflw >= 10);
    vundflw = vundflw -10;   // underflow bug"""),
}


def main() -> None:
    from src import graph_v3 as G
    with open(os.path.join(REPO, "data/function_graphs_v3/functions.json")) as f:
        fns = {x["function_id"]: x for x in json.load(f)}
    with open(os.path.join(REPO, "data/splits/fgat_v3/test.json")) as f:
        labels = {e["function_id"]: e["label"] for e in json.load(f)["entries"]}
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for fid, (rule, old, new) in PATCHES.items():
        meta = fns[fid]
        assert labels[fid] in (1, 2), fid
        raw = open(os.path.join(REPO, meta["path"]), "rb").read()
        s, e = meta["start_byte"], meta["end_byte"]
        fn_text = raw[s:e].decode()
        assert fn_text.count(old) == 1, (fid, "edit does not match exactly once")
        new_fn = fn_text.replace(old, new)
        patched = raw[:s] + new_fn.encode() + raw[e:]
        name = fid.replace("/", "__").replace("#", "_") + ".sol"
        path = os.path.join(OUT, name)
        with open(path, "wb") as f:
            f.write(patched)
        ctx = G.FileContext(patched)
        hits = [n for n in G.function_nodes(ctx.tree.root_node)
                if (n.start_byte, n.end_byte) == (s, s + len(new_fn.encode()))]
        assert len(hits) == 1, (fid, "patched function not located")
        rows.append({"function_id": fid, "label": labels[fid], "rule": rule,
                     "original_path": meta["path"], "original_source_sha256": meta["source_sha256"],
                     "patched_path": os.path.relpath(path, REPO),
                     "patched_source_sha256": hashlib.sha256(patched).hexdigest(),
                     "start_byte": s, "end_byte": s + len(new_fn.encode())})
        print(fid, rule, "->", rows[-1]["patched_path"])
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump({"patches": rows}, f, indent=1)


if __name__ == "__main__":
    main()
