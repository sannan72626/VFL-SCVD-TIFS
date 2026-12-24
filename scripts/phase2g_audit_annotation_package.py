"""Read-only audit of the Phase 2F P4 annotation package (blinding, completeness, selection bias).

    env -u PURECHAIN_PRIVATE_KEY python3 -I -B scripts/phase2g_audit_annotation_package.py

Reads phase2f/annotation_package/, phase2f/evidence_ledger.json,
phase2f/pilot_validation/functions.json and the frozen Web3Bugs store. Changes
none of them. Writes phase2g/annotation_audit.json (refuses to overwrite).

Report-text matches (Medium findings naming a control function) are leads for
human review, not labels: a function name can collide with an unrelated function.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "phase2f" / "annotation_package"
LEDGER = ROOT / "phase2f" / "evidence_ledger.json"
FUNCTIONS = ROOT / "phase2f" / "pilot_validation" / "functions.json"
OUT = ROOT / "phase2g" / "annotation_audit.json"

ANNOTATOR_FILES = {"items.csv", "GUIDELINES.md", "annotations_A.csv", "annotations_B.csv"}
ADJUDICATOR_ONLY = {"KEY_UNBLINDING.csv", "SOURCES_UNBLINDING.csv", "MACHINE_PROPOSED_NOT_ANNOTATION.json"}
# Words in source comments that point an annotator at a class or at an author's safety claim.
HINT_RE = re.compile(r"reentran|re-entran|overflow|underflow|wrap-?around|truncat|safe from|cannot overflow|"
                     r"\btodo\b|fixme|\bbug\b|vulnerab|exploit|attack|@audit", re.I)
COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
SECTION_RE = re.compile(r"^## \[\[(?P<id>[HM]-\d+)\] (?P<title>.*?)\]\((?P<url>[^)]*)\)", re.M)
CLASS_TITLE_RE = {"reentrancy": re.compile(r"reentr|re-entr|reenter|re-enter", re.I),
                  "arithmetic": re.compile(r"overflow|underflow|wrap-?around|truncat|downcast|unsafe\W*(?:type\W*)?cast|"
                                           r"integer|unchecked (?:block|math|arithmetic)", re.I)}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def report_sections(text: str) -> list[dict]:
    heads = list(SECTION_RE.finditer(text))
    out = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[m.end():end]
        # Cut at the next top-level heading (e.g. "# Medium Risk Findings", "# Low Risk ...").
        cut = re.search(r"^# ", body, re.M)
        out.append({"id": m["id"], "title": m["title"], "url": m["url"],
                    "body": body[:cut.start()] if cut else body})
    return out


def describe(vals: list[float]) -> dict:
    return {"n": len(vals), "median": statistics.median(vals) if vals else None,
            "mean": round(statistics.fmean(vals), 2) if vals else None}


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    ledger = json.loads(LEDGER.read_text())
    store = ROOT / ledger["store"]
    fns = {f["function_id"]: f for f in json.loads(FUNCTIONS.read_text())}
    items = read_csv(PKG / "items.csv")
    key = {r["item_id"]: r for r in read_csv(PKG / "KEY_UNBLINDING.csv")}
    srcs = {r["item_id"]: r for r in read_csv(PKG / "SOURCES_UNBLINDING.csv")}
    out: dict = {"package": str(PKG.relative_to(ROOT)),
                 "package_files_sha256": {str(p.relative_to(PKG)): sha(p.read_bytes())
                                          for p in sorted(PKG.rglob("*")) if p.is_file()}}

    # ---- completeness -------------------------------------------------------------------
    problems = []
    ids = [r["item_id"] for r in items]
    if len(ids) != len(set(ids)):
        problems.append("duplicate item ids")
    if set(ids) != set(key) or set(ids) != set(srcs):
        problems.append("items / key / sources id sets differ")
    for who in ("A", "B"):
        rows = read_csv(PKG / f"annotations_{who}.csv")
        if [r["item_id"] for r in rows] != ids:
            problems.append(f"annotations_{who}.csv ids/order differ from items.csv")
        if any(r["label"].strip() for r in rows):
            problems.append(f"annotations_{who}.csv already has labels")
    snippet_mismatch, context_mismatch = [], []
    for r in items:
        f = fns[key[r["item_id"]]["function_id"]]
        raw = (store / f["path"]).read_bytes()
        body = raw[f["start_byte"]:f["end_byte"]]
        snip = (PKG / r["snippet"]).read_bytes()
        if not snip.endswith(body + b"\n") or sha(body) != f["function_text_sha256"]:
            snippet_mismatch.append(r["item_id"])
        if (PKG / r["context"]).read_bytes() != raw or r["lines"] != f"{f['start_line']}-{f['end_line']}":
            context_mismatch.append(r["item_id"])
    per_class = Counter(r["question"] for r in items)
    kinds = Counter((r["question"], key[r["item_id"]]["item_kind"]) for r in items)
    out["completeness"] = {
        "items": len(items), "per_class": dict(per_class),
        "per_class_kind": {f"{c}/{k}": n for (c, k), n in sorted(kinds.items())},
        "snippet_body_mismatch": snippet_mismatch, "context_file_mismatch": context_mismatch,
        "problems": problems,
        "functions_in_both_classes": sorted(fid for fid, n in Counter(
            key[i]["function_id"] for i in ids).items() if n > 1),
        "sink_lines_column_present": "sink_lines" in read_csv(PKG / "annotations_A.csv")[0],
    }

    # ---- blinding -----------------------------------------------------------------------
    pkg_files = {p.name for p in PKG.iterdir() if p.is_file()}
    item_hint, item_comment_lines = {}, {}
    for r in items:
        f = fns[key[r["item_id"]]["function_id"]]
        body = (store / f["path"]).read_bytes()[f["start_byte"]:f["end_byte"]].decode("utf-8", "replace")
        comments = COMMENT_RE.findall(body)
        item_comment_lines[r["item_id"]] = sum(c.count("\n") + 1 for c in comments)
        hits = sorted({h.lower() for c in comments for h in HINT_RE.findall(c)})
        if hits:
            item_hint[r["item_id"]] = {"question": r["question"], "kind": key[r["item_id"]]["item_kind"],
                                       "terms": hits}
    ctx_hints = {}
    for p in sorted((PKG / "context").glob("*.sol")):
        text = p.read_text("utf-8", "replace")
        hits = Counter(h.lower() for c in COMMENT_RE.findall(text) for h in HINT_RE.findall(c))
        if hits:
            ctx_hints[p.name] = dict(hits)
    reports_dir = store / "reports"
    searchable = sum(1 for r in items if fns[key[r["item_id"]]["function_id"]]["contract"] in
                     (reports_dir / f"{fns[key[r['item_id']]['function_id']]['contest']}.md").read_text("utf-8", "replace"))
    out["blinding"] = {
        "adjudicator_only_files_inside_annotator_directory": sorted(ADJUDICATOR_ONLY & pkg_files),
        "comments_present_in_snippets_and_context": True,
        "items_with_comment_lines_in_function": sum(1 for v in item_comment_lines.values() if v),
        "items_with_hint_terms_in_function_comments": item_hint,
        "hint_terms_in_context_file_comments": ctx_hints,
        "items_whose_contract_name_appears_in_public_report": searchable,
        "note": "every item is original, identifiable contest code; blinding against web search "
                "depends on annotator compliance only",
    }

    # ---- selection bias ----------------------------------------------------------------
    feats = defaultdict(lambda: defaultdict(list))
    file_mix = defaultdict(Counter)
    for r in items:
        k = key[r["item_id"]]
        f = fns[k["function_id"]]
        g = feats[r["question"]]["candidate" if k["item_kind"] == "candidate" else "control"]
        g.append({"lines": f["end_line"] - f["start_line"] + 1, "nodes": f["num_nodes"],
                  "external_member_calls": f["constructs"]["external_member_calls"],
                  "unresolved_calls": f["constructs"]["unresolved_calls"],
                  "arith_ops": sum(f["arith_semantics_of_operators"].values()),
                  "unchecked_ops": f["arith_semantics_of_operators"].get("unchecked_block", 0),
                  "wrapping_ops": f["arith_semantics_of_operators"].get("wrapping_pre_0_8", 0),
                  "version": f["version_context"]["version"]})
        file_mix[f["path"]][k["item_kind"]] += 1
    bias = {}
    for c, groups in feats.items():
        bias[c] = {}
        for g, rows in groups.items():
            d = {m: describe([x[m] for x in rows]) for m in
                 ("lines", "nodes", "external_member_calls", "unresolved_calls", "arith_ops",
                  "unchecked_ops", "wrapping_ops")}
            d["share_with_external_member_call"] = round(sum(x["external_member_calls"] > 0 for x in rows) / len(rows), 3)
            d["share_with_wrapping_or_unchecked_op"] = round(
                sum((x["unchecked_ops"] + x["wrapping_ops"]) > 0 for x in rows) / len(rows), 3)
            d["versions"] = dict(Counter(x["version"] for x in rows))
            bias[c][g] = d
    clusters = Counter(fns[key[i]["function_id"]]["duplicate_cluster"] for i in ids)
    families = Counter(next(e["source_family"] for e in ledger["entries"] if e["contest"] ==
                            fns[key[i]["function_id"]]["contest"]) for i in ids)
    out["selection_bias"] = {
        "by_class_and_group": bias,
        "files_with_only_controls": sorted(p for p, m in file_mix.items() if "candidate" not in m),
        "items_sharing_a_duplicate_cluster": sum(n for n in clusters.values() if n > 1),
        "items_per_project_family": dict(families.most_common()),
        "positive_share_in_calibration": {c: round(kinds[(c, "candidate")] / per_class[c], 3) for c in per_class},
    }

    # ---- Medium findings in the stored reports (Web3Bugs labels High only) ---------------
    medium = []
    for rep in sorted(reports_dir.glob("*.md"), key=lambda p: int(p.stem)):
        for s in report_sections(rep.read_text("utf-8", "replace")):
            if not s["id"].startswith("M-"):
                continue
            cls = [c for c, rx in CLASS_TITLE_RE.items() if rx.search(s["title"])]
            if cls:
                medium.append({"contest": rep.stem, "id": s["id"], "title": s["title"], "url": s["url"],
                               "classes_by_title": cls, "body": s["body"]})
    control_leads = []
    for r in items:
        k = key[r["item_id"]]
        if k["item_kind"] == "candidate":
            continue
        f = fns[k["function_id"]]
        name_rx = re.compile(rf"\b{re.escape(f['function_name'])}\s*\(" if f["function_name"] else r"(?!)")
        for m in medium:
            if m["contest"] == f["contest"] and r["question"] in m["classes_by_title"] and name_rx.search(m["body"]):
                control_leads.append({"item_id": r["item_id"], "question": r["question"],
                                      "function": f"{f['contract']}.{f['function_name']}",
                                      "medium_finding": f"{m['contest']}/{m['id']}", "title": m["title"]})
    out["medium_findings_in_stored_reports"] = {
        "note": "Web3Bugs bugs.csv labels High findings only; these Medium findings carry no Web3Bugs label. "
                "Title regex triage; each needs human reading before it is evidence.",
        "by_class": {c: sum(c in m["classes_by_title"] for m in medium) for c in CLASS_TITLE_RE},
        "findings": [{k: v for k, v in m.items() if k != "body"} for m in medium],
        "controls_named_in_a_same_class_medium_finding": control_leads,
    }
    out["generated_by"] = "scripts/phase2g_audit_annotation_package.py"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "x") as fh:
        json.dump(out, fh, indent=1)
    show = {k: v for k, v in out.items() if k not in ("package_files_sha256",)}
    print(json.dumps(show, indent=1)[:12000])


if __name__ == "__main__":
    main()
