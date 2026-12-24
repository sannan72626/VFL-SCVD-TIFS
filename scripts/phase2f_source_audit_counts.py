"""Reproducible counts behind the Phase 2F source inventory.

    env -u PURECHAIN_PRIVATE_KEY python3 -I -B scripts/phase2f_source_audit_counts.py <meta_dir>

<meta_dir> holds metadata fetched (as data, never executed) during the Phase 2F
source audit: Web3Bugs results/bugs.csv, the CGT consolidated.csv, the
DeFiHackLabs README incident index (one "[YYYYMMDD Name](#anchor)" line per
incident) and NVD 2.0 keyword-search JSON. Third-party files are not copied into
the repository; their sha256 and the derived counts are written to
phase2f/source_audit_counts.json (refuses to overwrite).

Title/keyword matches are triage only: a DeFiHackLabs title containing
"reentran" is not a verified function-level positive.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "phase2f" / "source_audit_counts.json"
INPUTS = {"web3bugs_bugs_csv": "w3b_bugs.csv", "cgt_consolidated_csv": "cgt_consolidated.csv",
          "defihacklabs_index": "dfhl_index.txt",
          "nvd_smart_contract_overflow": "nvd_smart_contract_overflow.json",
          "nvd_smart_contract_underflow": "nvd_smart_contract_underflow.json",
          "nvd_smart_contract_reentrancy": "nvd_smart_contract_reentrancy.json",
          "nvd_ethereum_token_overflow": "nvd_Ethereum_token_overflow.json"}
RE_REENTRANCY = re.compile(r"reentran|re-entran|read-only-reentr", re.I)
RE_ARITH = re.compile(r"overflow|underflow|integer|precision-loss-overflow", re.I)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    meta = Path(sys.argv[1])
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    out = {"inputs_sha256": {k: hashlib.sha256((meta / v).read_bytes()).hexdigest() for k, v in INPUTS.items()}}

    rows = list(csv.reader(open(meta / INPUTS["web3bugs_bugs_csv"]), skipinitialspace=True))[1:]
    out["web3bugs"] = {"bugs": len(rows), "contests": len({r[0] for r in rows}),
                       "by_label": dict(sorted(Counter(r[2] for r in rows).items())),
                       "L1_contests": len({r[0] for r in rows if r[2] == "L1"}),
                       "L7_contests": len({r[0] for r in rows if r[2] == "L7"})}

    cgt = list(csv.DictReader(open(meta / INPUTS["cgt_consolidated_csv"]), delimiter=";"))
    pos = [r for r in cgt if r["property_holds"] == "t"]
    # Class by CGT's own normalised SWC column (107 reentrancy, 101 arithmetic, 116 block values as time).
    swc_cls = {"107": "reentrancy", "101": "arithmetic", "116": "timestamp"}
    cgt_out = {}
    for c in ("reentrancy", "arithmetic", "timestamp"):
        rs = [r for r in pos if swc_cls.get(r["swc"]) == c]
        cgt_out[c] = {"positive_rows": len(rs), "distinct_fp_sol": len({r["fp_sol"] for r in rs if r["fp_sol"]}),
                      "by_dataset": dict(Counter(r["dataset"] for r in rs).most_common()),
                      "properties": sorted({r["property"] for r in rs})}
    out["cgt"] = {"rows": len(cgt), "positive_rows": len(pos), "datasets": sorted({r["dataset"] for r in cgt}),
                  "classified_by": "swc column", "label_granularity": "contract (address / source fingerprint); no function field",
                  "by_class": cgt_out}

    titles = [l.strip() for l in open(meta / INPUTS["defihacklabs_index"]) if l.strip()]
    out["defihacklabs"] = {"incidents_in_index": len(titles),
                           "title_matches_reentrancy": sum(bool(RE_REENTRANCY.search(t)) for t in titles),
                           "title_matches_arithmetic": sum(bool(RE_ARITH.search(t)) for t in titles),
                           "first": titles[-1][:40], "last": titles[0][:40],
                           "note": "title regex triage; victim source is not in the repository"}

    nvd = {}
    for k in [k for k in INPUTS if k.startswith("nvd_")]:
        d = json.loads((meta / INPUTS[k]).read_text())
        vs = [v["cve"] for v in d["vulnerabilities"]]
        cwe = Counter(w["value"] for v in vs for x in v.get("weaknesses", []) for w in x["description"])
        nvd[k] = {"totalResults": d["totalResults"], "returned": len(vs),
                  "by_year": dict(sorted(Counter(v["published"][:4] for v in vs).items())),
                  "cwe": dict(cwe.most_common(5)),
                  "cve_2018_13xxx": sum(v["id"].startswith("CVE-2018-13") for v in vs)}
    out["nvd"] = nvd
    out["generated_by"] = "scripts/phase2f_source_audit_counts.py"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "x") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "inputs_sha256"}, indent=1)[:4000])


if __name__ == "__main__":
    main()
