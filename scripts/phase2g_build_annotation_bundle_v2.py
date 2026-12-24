"""Corrected two-annotator calibration bundle (P4, v2) for Phase 2G.

    PYTHONPATH=<tree-sitter overlay>:. env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B \
        scripts/phase2g_build_annotation_bundle_v2.py

Reads phase2f/evidence_ledger.json, phase2f/pilot_validation/{functions,files}.json
and the frozen raw store (all unchanged); writes phase2g/annotation_bundle_v2/
(refuses to overwrite). Corrects the Phase 2F package defects recorded in
phase2g/annotation_audit.json:

  * annotator/ and adjudicator_only/ are separate directories; nothing that
    reveals an item's kind, bug id or source path is in annotator/;
  * comments are blanked in snippets and context files (src/graph_v3.blank_comments,
    offsets and line numbers preserved), as PHASE2C_FEASIBILITY.md section 5.5 requires;
  * the answer template has sink_lines and subtype columns;
  * candidates are the same as Phase 2F (every in-store function a Web3Bugs High
    finding names for the class); each candidate gets one control matched on the
    surface cues that separated the Phase 2F groups (reentrancy: external member
    call present, unresolved call present; arithmetic: wrapping or unchecked
    operator present, SafeMath call present; both: 0.8+ or not), preferring the
    candidate's project family, then nearest line count, ties by
    sha256(SEED + function_id);
  * a control may not be named by any ledger entry, may not have its name appear
    in any High or Medium finding of its contest's stored report, may not share a
    duplicate cluster with a candidate or another control, and may not be an item
    in the other class question.

Controls are "no report finding", never verified negatives. No label, annotation
or agreement statistic is produced here.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from src.graph_v3 import blank_comments

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "phase2f" / "evidence_ledger.json"
FUNCTIONS = ROOT / "phase2f" / "pilot_validation" / "functions.json"
FILES = ROOT / "phase2f" / "pilot_validation" / "files.json"
OUT = ROOT / "phase2g" / "annotation_bundle_v2"
SEED = "phase2g-p4-v2"
CLASSES = ("reentrancy", "arithmetic")
SECTION_RE = re.compile(r"^## \[\[(?P<id>[HM]-\d+)\] (?P<title>.*?)\]\((?P<url>[^)]*)\)", re.M)
ANSWER_FIELDS = ["item_id", "question", "label", "sink_lines", "subtype", "confidence", "rationale", "notes"]


def sha(s: str | bytes) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def finding_bodies(text: str) -> list[str]:
    heads = list(SECTION_RE.finditer(text))
    out = []
    for i, m in enumerate(heads):
        body = text[m.end():heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        cut = re.search(r"^# ", body, re.M)          # next top-level heading, e.g. "# Low Risk Findings"
        out.append(m["title"] + "\n" + (body[:cut.start()] if cut else body))
    return out


def cues(c: str, f: dict) -> tuple:
    k = f["constructs"]
    v08 = f["version_context"]["version"] == "0.8+"
    if c == "reentrancy":
        return (k["external_member_calls"] > 0, k["unresolved_calls"] > 0, v08)
    ops = f["arith_semantics_of_operators"]
    return (ops.get("wrapping_pre_0_8", 0) + ops.get("unchecked_block", 0) > 0, k["safemath_calls"] > 0, v08)


def lines(f: dict) -> int:
    return f["end_line"] - f["start_line"] + 1


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    ledger = json.loads(LEDGER.read_text())
    store = ROOT / ledger["store"]
    fns = {f["function_id"]: f for f in json.loads(FUNCTIONS.read_text())}
    files_meta = {f["path"]: f for f in json.loads(FILES.read_text())}
    family = {e["contest"]: e["source_family"] for e in ledger["entries"]}

    named_any = {s["function_id"] for e in ledger["entries"] for s in e["sites"] if s["status"] == "in_store"}
    cands = {c: {} for c in CLASSES}
    for e in ledger["entries"]:
        for s in e["sites"]:
            if s["status"] == "in_store" and s["role"] in ("primary", "also_named"):
                cands[e["category"]].setdefault(s["function_id"], []).append(e)
    cand_all = set().union(*cands.values())
    cand_clusters = {fns[f]["duplicate_cluster"] for f in cand_all}

    report_text = {}
    for contest in {f["contest"] for f in fns.values()}:
        p = store / "reports" / f"{contest}.md"
        report_text[contest] = "\n".join(finding_bodies(p.read_text("utf-8", "replace"))) if p.exists() else ""

    excluded = {"named_in_ledger": 0, "name_in_high_or_medium_finding": 0, "candidate_duplicate_cluster": 0,
                "not_function_definition": 0}
    base_pool = []
    for f in sorted(fns.values(), key=lambda f: f["function_id"]):
        if f["kind"] not in ("function_definition", "fallback_receive_definition"):
            excluded["not_function_definition"] += 1
        elif f["function_id"] in named_any:
            excluded["named_in_ledger"] += 1
        elif re.search(rf"\b{re.escape(f['function_name'])}\b", report_text[f["contest"]]):
            excluded["name_in_high_or_medium_finding"] += 1
        elif f["duplicate_cluster"] in cand_clusters:
            excluded["candidate_duplicate_cluster"] += 1
        else:
            base_pool.append(f)

    items, used, used_clusters, matching = [], set(cand_all), set(cand_clusters), []
    for c in CLASSES:
        triage = (lambda f: f["constructs"]["external_member_calls"] + f["constructs"]["unresolved_calls"] > 0) \
            if c == "reentrancy" else (lambda f: sum(f["arith_semantics_of_operators"].values()) > 0)
        for fid in sorted(cands[c], key=lambda x: sha(SEED + x)):
            cf = fns[fid]
            items.append({"cls": c, "fid": fid, "kind": "candidate", "bugs": [e["bug_id"] for e in cands[c][fid]]})
            want, fam = cues(c, cf), family[cf["contest"]]
            choice, level = None, None
            for level, ok in (("family+cues", lambda f: family[f["contest"]] == fam and cues(c, f) == want),
                              ("cues", lambda f: cues(c, f) == want),
                              ("cues_without_version", lambda f: cues(c, f)[:2] == want[:2]),
                              ("triage_only", lambda f: True)):
                pool = [f for f in base_pool if f["function_id"] not in used and f["duplicate_cluster"]
                        not in used_clusters and triage(f) and ok(f)]
                if pool:
                    choice = min(pool, key=lambda f: (abs(lines(f) - lines(cf)), sha(SEED + f["function_id"])))
                    break
            if choice is None:
                matching.append({"question": c, "candidate": fid, "control": "", "match_level": "none"})
                continue
            used.add(choice["function_id"])
            used_clusters.add(choice["duplicate_cluster"])
            items.append({"cls": c, "fid": choice["function_id"], "kind": "control_no_report_finding", "bugs": []})
            matching.append({"question": c, "candidate": fid, "control": choice["function_id"], "match_level": level,
                             "candidate_cues": str(want), "control_cues": str(cues(c, choice)),
                             "candidate_lines": lines(cf), "control_lines": lines(choice),
                             "candidate_family": fam, "control_family": family[choice["contest"]]})

    rng = random.Random(SEED)
    rng.shuffle(items)
    paths = sorted({fns[i["fid"]]["path"] for i in items})
    aliases = {p: f"S{n:02d}" for n, p in enumerate(rng.sample(paths, len(paths)), 1)}
    ann, adj = OUT / "annotator", OUT / "adjudicator_only"
    (ann / "snippets").mkdir(parents=True)
    (ann / "context").mkdir()
    adj.mkdir()
    blanked = {p: blank_comments((store / p).read_bytes()) for p in paths}
    for p, a in aliases.items():
        (ann / "context" / f"{a}.sol").write_bytes(blanked[p])

    rows, key, sources = [], [], []
    for n, it in enumerate(items, 1):
        iid = f"Q-{n:03d}"
        f = fns[it["fid"]]
        fm = files_meta[f["path"]]
        head = (f"// item {iid} | question: {it['cls']}\n"
                f"// context: context/{aliases[f['path']]}.sol lines {f['start_line']}-{f['end_line']}"
                f" (comments blanked)\n"
                f"// pragma: {', '.join(fm['pragma']) or 'none'} | compiler: {fm['resolved_solc'] or 'unresolved'}"
                f" ({fm['resolved_solc_status']})\n")
        (ann / "snippets" / f"{iid}.txt").write_bytes(
            head.encode() + blanked[f["path"]][f["start_byte"]:f["end_byte"]] + b"\n")
        rows.append({"item_id": iid, "question": it["cls"], "snippet": f"snippets/{iid}.txt",
                     "context": f"context/{aliases[f['path']]}.sol", "lines": f"{f['start_line']}-{f['end_line']}"})
        key.append({"item_id": iid, "question": it["cls"], "item_kind": it["kind"], "function_id": f["function_id"],
                    "bug_ids": ";".join(it["bugs"]), "project_family": family[f["contest"]],
                    "duplicate_cluster": f["duplicate_cluster"],
                    "negative_status": "" if it["bugs"] else "no report finding, not verified negative"})
        sources.append({"item_id": iid, "alias": aliases[f["path"]], "path": f["path"],
                        "url": f"https://raw.githubusercontent.com/ZhangZhuoSJTU/Web3Bugs/{ledger['store_commit']}/{f['path']}",
                        "spdx": fm["spdx"]})

    def write_csv(path: Path, recs: list[dict], fields: list[str]) -> None:
        with open(path, "x", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(recs)

    write_csv(ann / "items.csv", rows, list(rows[0]))
    write_csv(ann / "answer_template.csv",
              [{"item_id": r["item_id"], "question": r["question"]} for r in rows], ANSWER_FIELDS)
    write_csv(adj / "KEY.csv", key, list(key[0]))
    write_csv(adj / "SOURCES.csv", sources, list(sources[0]))
    write_csv(adj / "CONTROL_MATCHING.csv", matching, list(max(matching, key=len)))
    write_csv(adj / "clusters_for_bootstrap.csv",
              [{"item_id": k["item_id"], "cluster": k["project_family"]} for k in key], ["item_id", "cluster"])
    status = {"p4_status": "BLOCKED: no human annotations exist; answer_template.csv is blank; no agreement "
                           "statistic has been computed",
              "seed": SEED, "kappa_min_per_class": 0.70,
              "per_class": {c: {"items": sum(i["cls"] == c for i in items),
                                "candidates": sum(i["cls"] == c and i["kind"] == "candidate" for i in items),
                                "controls": sum(i["cls"] == c and i["kind"] != "candidate" for i in items),
                                "match_levels": {lv: sum(m["question"] == c and m["match_level"] == lv
                                                         for m in matching)
                                                 for lv in sorted({m["match_level"] for m in matching})}}
                            for c in CLASSES},
              "control_pool_exclusions": excluded, "control_pool_size": len(base_pool),
              "context_files": len(aliases),
              "annotator_files_sha256": {str(p.relative_to(OUT)): sha(p.read_bytes())
                                         for p in sorted(ann.rglob("*")) if p.is_file()},
              "inputs_sha256": {"ledger": sha(LEDGER.read_bytes()), "functions": sha(FUNCTIONS.read_bytes()),
                                "files": sha(FILES.read_bytes())},
              "note": "PHASE2C_FEASIBILITY.md section 5.5 asks for >=30 functions per class; this bundle meets it "
                      "as items (candidates + matched controls), not as positives. Controls are not verified "
                      "negatives. No fresh candidates remain for recalibration if the gate fails.",
              "generated_by": "scripts/phase2g_build_annotation_bundle_v2.py"}
    with open(OUT / "STATUS.json", "x") as fh:
        json.dump(status, fh, indent=1)
    print(json.dumps({k: status[k] for k in ("per_class", "control_pool_exclusions", "control_pool_size",
                                             "context_files")}, indent=1))


if __name__ == "__main__":
    main()
