"""Count independent positive units per class and source (Phase 2C, read-only).

    env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B scripts/phase2c_independent_units.py

Reads data/function_graphs_v2/{functions,label_ledger}.json and the source
files. Each level merges rows that a leakage-aware split would have to keep
together; the last level abstracts SolidiFI's per-injection suffixes
(_intou13, _re_ent21, ...) and numeric literals, so it approximates one row
per injected template instance. Writes phase2c/independent_units.json.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "data" / "function_graphs_v2"
OUT = ROOT / "phase2c" / "independent_units.json"
CLASS = {1: "reentrancy", 2: "arithmetic", 3: "timestamp"}
COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
SUFFIX_RE = re.compile(r"_(intou|ovrflow|re_ent|tmstmp|unchk|txorigin|TOD)\d+")


def normalise(text: str, abstract: bool) -> str:
    t = COMMENT_RE.sub(" ", text)
    if abstract:
        t = re.sub(r"\d+", "N", SUFFIX_RE.sub("_X", t))
    return re.sub(r"\s+", " ", t).strip()


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    funcs = {f["function_id"]: f for f in json.loads((V2 / "functions.json").read_text())}
    ledger = json.loads((V2 / "label_ledger.json").read_text())
    src, units = {}, defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    for r in ledger:
        if r["status"] != "positive":
            continue
        f = funcs[r["function_id"]]
        if f["path"] not in src:
            src[f["path"]] = (ROOT / f["path"]).read_bytes()
        text = src[f["path"]][f["start_byte"]:f["end_byte"]].decode(errors="replace")
        u = units[CLASS[r["label"]]][f["dataset"]]
        u["rows"].add(r["function_id"])
        u["families"].add(r["family"])
        u["source_files"].add(f["source_sha256"])
        u["injection_templates"].update(r["templates"] or [])
        u["function_text"].add(f["function_text_sha256"])
        u["canonical_model_input"].add(f["canonical_model_input_sha256"])
        u["code_without_comments"].add(normalise(text, False))
        u["code_without_comments_suffixes_literals_abstracted"].add(normalise(text, True))
    record = {
        "status": "exploratory",
        "counts": {c: {d: {k: len(v) for k, v in lv.items()} for d, lv in dv.items()}
                   for c, dv in sorted(units.items())},
        "caveat": "Upper bounds on independence: SmartBugs clone families and cross-benchmark "
                  "overlap are not merged here, and the two sources are not deduplicated "
                  "against each other.",
    }
    OUT.write_text(json.dumps(record, indent=1))
    print(json.dumps(record["counts"], indent=1))


if __name__ == "__main__":
    main()
