"""Build refined function manifest using security feature flags.

Original labels were propagated from contract level → noisy.
Refined labels use per-function security features to verify the label.

Security feature indices in x[:, 33:41]:
  0: SEC_EXT_CALL      - function makes external call
  1: SEC_STATE_WRITE   - function modifies contract state
  2: SEC_TIMESTAMP     - uses block.timestamp
  3: SEC_BLOCKHASH     - uses blockhash
  4: SEC_ARITH         - arithmetic operations (overflow-relevant)
  5: SEC_TX_ORIGIN     - uses tx.origin
  6: SEC_PAYABLE       - function is payable
  7: SEC_FN_HAS_CALL   - function contains any call instruction

Refinement rules:
  label 1 (reentrancy):  contract_label=1 AND (EXT_CALL OR FN_HAS_CALL)
  label 2 (arithmetic):  contract_label=2 AND ARITH
  label 3 (timestamp):   contract_label=3 AND (TIMESTAMP OR BLOCKHASH)
  otherwise:             label 0 (clean)
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent
SRC_MANIFEST  = ROOT / "data" / "function_manifest.json"
OUT_MANIFEST  = ROOT / "data" / "function_manifest_refined.json"


def get_sec_max(path: str) -> list[float]:
    g = torch.load(path, weights_only=False)
    return g.x[:, 33:41].max(dim=0).values.tolist()


def refine_label(orig_label: int, sec: list[float]) -> int:
    ext_call     = sec[0] > 0.5
    state_write  = sec[1] > 0.5
    timestamp    = sec[2] > 0.5
    blockhash    = sec[3] > 0.5
    arith        = sec[4] > 0.5
    fn_has_call  = sec[7] > 0.5

    if orig_label == 1:  # reentrancy
        return 1 if (ext_call or fn_has_call) else 0
    elif orig_label == 2:  # arithmetic
        return 2 if arith else 0
    elif orig_label == 3:  # timestamp
        return 3 if (timestamp or blockhash) else 0
    return 0


def main():
    with open(SRC_MANIFEST) as f:
        entries = [e for e in json.load(f) if e.get("parse_ok", True)]

    print(f"Processing {len(entries)} entries ...")
    refined = []
    relabeled = 0
    from collections import Counter
    orig_dist = Counter(e["label"] for e in entries)
    new_dist  = Counter()

    for i, e in enumerate(entries):
        if i % 5000 == 0:
            print(f"  {i}/{len(entries)} ...", flush=True)
        sec = get_sec_max(e["path"])
        new_label = refine_label(e["label"], sec)
        new_entry = dict(e)
        new_entry["orig_label"] = e["label"]
        new_entry["label"] = new_label
        refined.append(new_entry)
        new_dist[new_label] += 1
        if new_label != e["label"]:
            relabeled += 1

    print(f"\nOriginal dist: {dict(sorted(orig_dist.items()))}")
    print(f"Refined dist:  {dict(sorted(new_dist.items()))}")
    print(f"Relabeled {relabeled}/{len(entries)} = {100*relabeled/len(entries):.1f}%")

    with open(OUT_MANIFEST, "w") as f:
        json.dump(refined, f)
    print(f"Saved: {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
