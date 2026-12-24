"""Blinded two-annotator calibration package for the Phase 2F pilot (P4).

    env -u PURECHAIN_PRIVATE_KEY python3 -I -B scripts/phase2f_build_annotation_package.py

Reads phase2f/evidence_ledger.json, phase2f/pilot_validation/functions.json and
the frozen raw store; writes phase2f/annotation_package/ (refuses to overwrite).

Items per target class (reentrancy, arithmetic):
  * candidates: every in-store function a Web3Bugs finding names as vulnerable
    (ledger site role primary/also_named), whatever its machine-proposed fit;
  * controls: functions from the same stored files that no finding names (any
    class, any role), chosen by syntactic triage only (reentrancy: an external
    member call; arithmetic: an arithmetic operator), ordered by
    sha256(SEED + function_id), until the class has TARGET items. A control has
    "no report finding" and is NOT a verified negative.
Items are shuffled together with a fixed seed and given opaque ids. Annotators see
only snippets/ and context/ (blinded file aliases); KEY_UNBLINDING.csv,
SOURCES_UNBLINDING.csv and MACHINE_PROPOSED_NOT_ANNOTATION.json are for the
adjudicator after both annotators have finished. No annotation is produced here.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "phase2f" / "evidence_ledger.json"
FUNCTIONS = ROOT / "phase2f" / "pilot_validation" / "functions.json"
OUT = ROOT / "phase2f" / "annotation_package"
SEED = "phase2f-p4-v1"
TARGET = 30
CLASSES = ("reentrancy", "arithmetic")
LABELS = ("VULNERABLE", "NOT_VULNERABLE", "UNDETERMINABLE")

GUIDELINES = """# Phase 2F annotation guidelines (P4 calibration)

Two annotators label every item independently. Do not discuss items, do not look
at KEY_UNBLINDING.csv, SOURCES_UNBLINDING.csv or MACHINE_PROPOSED_NOT_ANNOTATION.json,
and do not search for the code online (Code4rena / Web3Bugs reports would unblind it)
until both CSVs are final.

Each item is one Solidity function (snippets/<item_id>.txt) plus its whole source
file (context/<alias>.sol; comments are left as in the original). The `question`
column says which class to judge. Answer for the function as written, under
the compiler version shown in the snippet header.

Labels (column `label`, exactly one):
- VULNERABLE: the function itself contains the defect below and an attacker can reach it.
- NOT_VULNERABLE: you looked for the defect and it is not there as far as the
  visible code shows.
- UNDETERMINABLE: the answer depends on code that is not visible (imports, base
  contracts, token behaviour) and cannot be judged from the file.

Reentrancy (question = reentrancy): an external call, token transfer/mint or
callback (ERC721/ERC777/ERC1155 hooks included) happens before this function
finishes the state updates it relies on, so re-entering lets an attacker
observe or exploit stale state. A defect that sits only inside an imported library
is UNDETERMINABLE unless the function's own ordering is wrong.

Arithmetic (question = arithmetic): an integer operation in this function
silently wraps (Solidity <0.8, or inside `unchecked` in >=0.8) with
security-relevant effect. A checked operation that only reverts is NOT a wrap; a
narrowing or sign cast that truncates is recorded in `notes` as "cast", with label
VULNERABLE if exploitable.

Also fill `confidence` (1 = guess, 2 = likely, 3 = certain) and a one-line
`rationale`. Leave no `label` blank: scripts/phase2f_annotation_kappa.py refuses
incomplete files.
"""


def sha(s: str | bytes) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    ledger = json.loads(LEDGER.read_text())
    store = ROOT / ledger["store"]
    fns = {f["function_id"]: f for f in json.loads(FUNCTIONS.read_text())}

    named_any = {s["function_id"] for e in ledger["entries"] for s in e["sites"] if s["status"] == "in_store"}
    cands = {c: {} for c in CLASSES}
    for e in ledger["entries"]:
        for s in e["sites"]:
            if s["status"] == "in_store" and s["role"] in ("primary", "also_named"):
                cands[e["category"]].setdefault(s["function_id"], []).append(e)

    def triage(c: str, f: dict) -> bool:
        if c == "reentrancy":
            return f["constructs"]["external_member_calls"] > 0
        return sum(f["arith_semantics_of_operators"].values()) > 0

    items = []
    for c in CLASSES:
        for fid, es in sorted(cands[c].items()):
            items.append({"cls": c, "fid": fid, "kind": "candidate",
                          "bugs": [e["bug_id"] for e in es],
                          "fits": sorted({e["fit_machine_proposed"] for e in es})})
        pool = sorted((f for f in fns.values() if f["function_id"] not in named_any and triage(c, f)
                       and f["kind"] in ("function_definition", "fallback_receive_definition")),
                      key=lambda f: sha(SEED + f["function_id"]))
        for f in pool[:max(0, TARGET - len(cands[c]))]:
            items.append({"cls": c, "fid": f["function_id"], "kind": "control_no_report_finding",
                          "bugs": [], "fits": []})

    rng = random.Random(SEED)
    rng.shuffle(items)
    paths = sorted({fns[i["fid"]]["path"] for i in items})
    aliases = {p: f"F{n:02d}" for n, p in enumerate(rng.sample(paths, len(paths)), 1)}
    files_meta = {f["path"]: f for f in json.loads((ROOT / "phase2f/pilot_validation/files.json").read_text())}

    (OUT / "snippets").mkdir(parents=True)
    (OUT / "context").mkdir()
    for p, a in aliases.items():
        (OUT / "context" / f"{a}.sol").write_bytes((store / p).read_bytes())

    rows, key, sources = [], [], []
    for n, it in enumerate(items, 1):
        iid = f"P4-{n:03d}"
        f = fns[it["fid"]]
        fm = files_meta[f["path"]]
        body = (store / f["path"]).read_bytes()[f["start_byte"]:f["end_byte"]]
        head = (f"// item {iid} | question: {it['cls']}\n"
                f"// context: context/{aliases[f['path']]}.sol lines {f['start_line']}-{f['end_line']}\n"
                f"// file SPDX-License-Identifier: {fm['spdx']} | pragma: {', '.join(fm['pragma']) or 'none'}"
                f" | compiler: {fm['resolved_solc'] or 'unresolved'} ({fm['resolved_solc_status']})\n"
                f"// contract {f['contract']}\n")
        (OUT / "snippets" / f"{iid}.txt").write_bytes(head.encode() + body + b"\n")
        rows.append({"item_id": iid, "question": it["cls"], "snippet": f"snippets/{iid}.txt",
                     "context": f"context/{aliases[f['path']]}.sol", "lines": f"{f['start_line']}-{f['end_line']}"})
        key.append({"item_id": iid, "question": it["cls"], "item_kind": it["kind"],
                    "function_id": f["function_id"], "bug_ids": ";".join(it["bugs"]),
                    "negative_status": "" if it["bugs"] else "no report finding, not verified negative"})
        sources.append({"item_id": iid, "alias": aliases[f["path"]], "path": f["path"],
                        "url": f"https://raw.githubusercontent.com/ZhangZhuoSJTU/Web3Bugs/{ledger['store_commit']}/{f['path']}",
                        "spdx": fm["spdx"]})

    def write_csv(name: str, recs: list[dict], fields: list[str]) -> None:
        with open(OUT / name, "x", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(recs)

    write_csv("items.csv", rows, list(rows[0]))
    blank = [{"item_id": r["item_id"], "question": r["question"], "label": "", "confidence": "",
              "rationale": "", "notes": ""} for r in rows]
    for who in ("A", "B"):
        write_csv(f"annotations_{who}.csv", blank, list(blank[0]))
    write_csv("KEY_UNBLINDING.csv", key, list(key[0]))
    write_csv("SOURCES_UNBLINDING.csv", sources, list(sources[0]))
    machine = {"WARNING": "Machine-proposed by the assistant that built Phase 2F. NOT an annotation, NOT "
                          "ground truth, unverified by any human. Do not use as a third annotator.",
               "proposals": [{"item_id": r["item_id"], "fit_machine_proposed": it["fits"] or None}
                             for r, it in zip(rows, items)]}
    with open(OUT / "MACHINE_PROPOSED_NOT_ANNOTATION.json", "x") as fh:
        json.dump(machine, fh, indent=1)
    with open(OUT / "GUIDELINES.md", "x") as fh:
        fh.write(GUIDELINES)
    status = {"p4_status": "INCOMPLETE: no human annotators available in Phase 2F; annotations_A.csv and "
                           "annotations_B.csv are blank; no agreement statistic has been computed",
              "seed": SEED, "target_per_class": TARGET, "labels": LABELS,
              "per_class": {c: {"items": sum(i["cls"] == c for i in items),
                                "candidates": sum(i["cls"] == c and i["kind"] == "candidate" for i in items),
                                "controls": sum(i["cls"] == c and i["kind"] != "candidate" for i in items)}
                            for c in CLASSES},
              "context_files": len(aliases),
              "ledger_sha256": sha(LEDGER.read_bytes()),
              "kappa_command": "env -u PURECHAIN_PRIVATE_KEY python3 -I -B scripts/phase2f_annotation_kappa.py "
                               "phase2f/annotation_package <out.json>",
              "generated_by": "scripts/phase2f_build_annotation_package.py"}
    with open(OUT / "STATUS.json", "x") as fh:
        json.dump(status, fh, indent=1)
    print(json.dumps(status["per_class"]), "context files", len(aliases))


if __name__ == "__main__":
    main()
