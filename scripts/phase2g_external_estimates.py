"""Grounded upper bounds on independent DeFiHackLabs incidents per class (title triage only).

    python3 -I -B scripts/phase2g_external_estimates.py <DeFiHackLabs README.md> <head.json> <out.json>

Reads the incident index of an untrusted, downloaded README (never executes it).
Each index line "[YYYYMMDD Name](path#anchor)" is one incident; the class comes
only from the incident title slug after "---" in the anchor. Families are the
distinct normalised names, so they are an upper bound: one project under two
names counts twice. These are leads, not labels: the victim source still needs a
licence (SPDX) check and two-annotator review before any use.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

LINE = re.compile(r"^\[(\d{8}) (.+?)\]\(([^#]*)#(.*)\)$")
CLASSES = {
    "reentrancy": re.compile(r"reentr"),
    "arithmetic": re.compile(r"overflow|underflow|interger|integer-truncation"),
    "arithmetic_broader_only": re.compile(r"unsafe-math|precision-truncation"),
}


def family(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    readme, head, out = (Path(x) for x in sys.argv[1:])
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    text = readme.read_text(encoding="utf-8")
    rows, unparsed = [], 0
    for line in text.splitlines():
        if not re.match(r"^\[\d{8} ", line):
            continue
        m = LINE.match(line.strip())
        if not m:
            unparsed += 1
            continue
        date, name, _, anchor = m.groups()
        title = anchor.split("---", 1)[1] if "---" in anchor else ""
        rows.append({"date": date, "name": name, "title_slug": title})
    res = {}
    taken: set[int] = set()
    for cls, rx in CLASSES.items():
        hits = [n for n, r in enumerate(rows) if rx.search(r["title_slug"]) and n not in taken]
        if cls != "arithmetic_broader_only":
            taken |= set(hits)
        fams = Counter(family(rows[n]["name"]) for n in hits)
        res[cls] = {"incidents": len(hits), "distinct_names": len(fams),
                    "names_with_multiple_incidents": {k: v for k, v in fams.items() if v > 1},
                    "by_year": dict(sorted(Counter(rows[n]["date"][:4] for n in hits).items())),
                    "incidents_list": [rows[n] for n in hits]}
    commits = json.loads(head.read_text())
    doc = {"source": "SunWeb3Sec/DeFiHackLabs README.md incident index",
           "head": (commits[0] if isinstance(commits, list) else commits).get("sha"),
           "readme_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
           "index_lines": len(rows), "unparsed_index_lines": unparsed,
           "method": "class from incident title slug only; families = distinct normalised names (upper bound)",
           "classes": res}
    with open(out, "x") as fh:
        json.dump(doc, fh, indent=1)
    print(json.dumps({c: {k: v[k] for k in ("incidents", "distinct_names", "names_with_multiple_incidents")}
                      for c, v in res.items()}, indent=1), "unparsed", unparsed, "lines", len(rows))


if __name__ == "__main__":
    main()
