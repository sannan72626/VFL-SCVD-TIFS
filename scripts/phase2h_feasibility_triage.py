"""Phase 2H: refine the DeFiHackLabs family upper bounds by title-slug triage only.

    python3 -I -B scripts/phase2h_feasibility_triage.py phase2g/external_estimates.json <out.json>

Reads the Phase 2G estimate (our own output; no downloaded file is opened) and
removes incidents whose title slug or name alone places them outside the primary
v3 task. Every rule is fixed here, before counting. The result is still an upper
bound on metadata leads: no source was fetched, no licence checked and no label
created. Incidents that are token-hook cases but do not say so in the slug are
NOT removed, so the true count is lower.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

# Rule order matters only for the reported reason; an incident is excluded once.
RE_RULES = [
    ("vyper_not_solidity", lambda r: "vyper" in r["title_slug"] or r["name"] in {"Curve", "UniSwapV1"}),
    ("token_hook_in_slug", lambda r: re.search(r"erc777|erc667|erc721|erc1155|erc1363|callback|hook", r["title_slug"])),
    ("read_only_reentrancy_cross_contract", lambda r: "read-only" in r["title_slug"]),
    ("cross_contract_reentrancy", lambda r: "cross-contract" in r["title_slug"]),
    ("no_identifiable_family", lambda r: r["name"].startswith("Unverified")),
]
AR_RULES = [
    ("truncating_cast_slice_D3", lambda r: "truncation" in r["title_slug"]),
]


def family(name: str) -> str:
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    return "raricapital" if key.startswith("raricapital") else key


def triage(rows: list[dict], rules) -> dict:
    kept, excluded = [], []
    for r in rows:
        reason = next((name for name, rule in rules if rule(r)), None)
        (excluded if reason else kept).append({**r, **({"excluded_by": reason} if reason else {})})
    reasons: dict[str, int] = {}
    for r in excluded:
        reasons[r["excluded_by"]] = reasons.get(r["excluded_by"], 0) + 1
    return {"incidents_in": len(rows), "incidents_kept": len(kept),
            "families_kept_upper_bound": len({family(r["name"]) for r in kept}),
            "excluded_by_reason": reasons, "kept": kept, "excluded": excluded}


def wilson_half_width(n: int, p: float = 0.5, z: float = 1.96) -> float:
    denom = 1 + z * z / n
    return z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    raw = src.read_bytes()
    est = json.loads(raw)
    cls = est["classes"]
    doc = {
        "input": str(src), "input_sha256": hashlib.sha256(raw).hexdigest(),
        "dfhl_head": est.get("head"),
        "status": "metadata upper bounds only; no source fetched, no licence checked, no label created",
        "reentrancy_primary": triage(cls["reentrancy"]["incidents_list"], RE_RULES),
        "arithmetic_primary": triage(cls["arithmetic"]["incidents_list"], AR_RULES),
        "wilson_95_half_width_p05": {n: round(wilson_half_width(n), 3) for n in (10, 20, 30, 40, 46, 60, 97)},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as fh:
        json.dump(doc, fh, indent=1)
    for k in ("reentrancy_primary", "arithmetic_primary"):
        t = doc[k]
        print(k, t["incidents_in"], "->", t["incidents_kept"], "families<=", t["families_kept_upper_bound"],
              t["excluded_by_reason"])
    print("wilson", doc["wilson_95_half_width_p05"])


if __name__ == "__main__":
    main()
