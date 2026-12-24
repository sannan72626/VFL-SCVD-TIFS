"""Explicit source identity and source-level ground truth (Phase 2B).

Every function graph is tied to one (dataset, category, source_path) triple
taken from the directory tree, never inferred from a label or from a stem
suffix such as "buggy_<N>". The historical builder resolved SolidiFI stems
by trying the label-mapped directory and then every directory, so the four
label-0 categories parsed Overflow-Underflow/buggy_<N>.sol; resolve_stem()
below accepts only an exact category token and raises otherwise.

Ground truth comes from the benchmark's own records, not from Slither and not
from contract-level labels:

* SolidiFI      buggy_contracts/<Category>/BugLog_<N>.csv lists each injected
                snippet as (loc, length, bug type, approach); loc is the 1-based
                first line in buggy_<N>.sol and the span is loc..loc+length-1.
                A span is "verified" only if its text contains the category's
                injected-identifier marker (e.g. _TOD13, _re_ent7).
* SmartBugs     vulnerabilities.json line annotations plus inline
                "// <yes> <report> CATEGORY" comments (which tag the next code
                line); the union is used and each annotation keeps its origin.

Task classes: 1 reentrancy, 2 arithmetic, 3 timestamp. Class 0 ("no known
bug") means: the function's source range overlaps no injected span of its file
(SolidiFI) and contains no annotated line (SmartBugs). It does not mean the
function was verified secure, and a function carrying a bug of another category
(TOD, unchecked send, access control, ...) is out of task, never class 0.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent.parent
SOLIDIFI_ROOT = ROOT / "data" / "solidifi_repo" / "buggy_contracts"
SMARTBUGS_ROOT = ROOT / "data" / "smartbugs_curated" / "dataset"
SMARTBUGS_VULNS = ROOT / "data" / "smartbugs_curated" / "vulnerabilities.json"

TASK_CLASSES = {0: "no_known_bug", 1: "reentrancy", 2: "arithmetic", 3: "timestamp"}


@dataclass(frozen=True)
class SolidiFICategory:
    directory: str
    stem_token: str          # data/build_solidifi_dataset.py: dir.lower().replace("-", "_")
    task_label: int | None   # None = out of task
    marker: str              # regex for the injected identifiers of this category


SOLIDIFI_CATEGORIES = {c.directory: c for c in (
    SolidiFICategory("Re-entrancy", "re_entrancy", 1, r"re_ent\d"),
    SolidiFICategory("Overflow-Underflow", "overflow_underflow", 2,
                     r"(intou|undrflow|ovrflow)\d|vundflw"),
    SolidiFICategory("Timestamp-Dependency", "timestamp_dependency", 3, r"tmstmp\d"),
    SolidiFICategory("TOD", "tod", None, r"_TOD\d"),
    SolidiFICategory("Unchecked-Send", "unchecked_send", None, r"unchk_send\d"),
    SolidiFICategory("Unhandled-Exceptions", "unhandled_exceptions", None, r"(unchk|uncheck)\d"),
    SolidiFICategory("tx.origin", "tx.origin", None, r"txorigin\d"),
)}
_SOLIDIFI_BY_TOKEN = {c.stem_token: c for c in SOLIDIFI_CATEGORIES.values()}

SMARTBUGS_TASK_LABEL = {"reentrancy": 1, "arithmetic": 2, "time_manipulation": 3}


class UnresolvedSource(LookupError):
    """A stem or path that does not name exactly one known source file."""


@dataclass(frozen=True)
class SourceRef:
    dataset: str     # "solidifi" | "smartbugs_curated"
    category: str    # directory name, e.g. "TOD" or "time_manipulation"
    path: str        # repo-relative path of the .sol file
    family: str      # solidifi_base_<N> (shared by all seven categories) or smartbugs_<cat>_<file>

    @property
    def abspath(self) -> Path:
        return ROOT / self.path

    @property
    def source_id(self) -> str:
        return f"{self.dataset}/{self.category}/{Path(self.path).name}"


def _rel(p: Path) -> str:
    return str(p.resolve().relative_to(ROOT.resolve()))


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def enumerate_sources() -> list[SourceRef]:
    """Every SolidiFI and SmartBugs curated source file, sorted, from the directory trees."""
    out = []
    for cat in sorted(SOLIDIFI_CATEGORIES):
        for sol in sorted((SOLIDIFI_ROOT / cat).glob("buggy_*.sol"),
                          key=lambda p: int(p.stem.split("_")[1])):
            n = int(sol.stem.split("_")[1])
            out.append(SourceRef("solidifi", cat, _rel(sol), f"solidifi_base_{n}"))
    for cat_dir in sorted(p for p in SMARTBUGS_ROOT.iterdir() if p.is_dir()):
        for sol in sorted(cat_dir.glob("*.sol")):
            out.append(SourceRef("smartbugs_curated", cat_dir.name, _rel(sol),
                                 f"smartbugs_{cat_dir.name}_{sol.stem}"))
    return out


def resolve_stem(contract_stem: str) -> SourceRef:
    """Source named by a historical contract_stem; exact category match or UnresolvedSource.

    solidifi_<category token>_buggy_<N> -> buggy_contracts/<Category>/buggy_<N>.sol
    <smartbugs category>_<file stem>    -> smartbugs_curated/dataset/<category>/<file>.sol
    Neither the label nor any other directory is consulted.
    """
    if contract_stem.startswith("solidifi_"):
        token, sep, n = contract_stem[len("solidifi_"):].rpartition("_buggy_")
        cat = _SOLIDIFI_BY_TOKEN.get(token)
        if not sep or cat is None or not n.isdigit():
            raise UnresolvedSource(f"{contract_stem}: unknown SolidiFI category token {token!r}")
        sol = SOLIDIFI_ROOT / cat.directory / f"buggy_{int(n)}.sol"
        if not sol.is_file():
            raise UnresolvedSource(f"{contract_stem}: {sol} does not exist")
        return SourceRef("solidifi", cat.directory, _rel(sol), f"solidifi_base_{int(n)}")
    matches = []
    for cat_dir in SMARTBUGS_ROOT.iterdir():
        prefix = cat_dir.name + "_"
        if cat_dir.is_dir() and contract_stem.startswith(prefix):
            sol = cat_dir / f"{contract_stem[len(prefix):]}.sol"
            if sol.is_file():
                matches.append(SourceRef("smartbugs_curated", cat_dir.name, _rel(sol),
                                         f"smartbugs_{cat_dir.name}_{sol.stem}"))
    if len(matches) != 1:
        raise UnresolvedSource(f"{contract_stem}: {len(matches)} SmartBugs curated matches")
    return matches[0]


# ------------------------------------------------------------------
# Ground truth
# ------------------------------------------------------------------

def normalise_template(text: str) -> str:
    """Snippet text with comments, whitespace runs and digit runs normalised.

    Injected SolidiFI snippets differ between insertions only by numeric
    identifier suffixes (play_TOD13 vs play_TOD27), so equal normalised text
    identifies one injection template.
    """
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    lines = [re.sub(r"\s+", " ", re.sub(r"//.*", "", l)).strip() for l in text.splitlines()]
    return re.sub(r"\d+", "#", "\n".join(l for l in lines if l))


@dataclass(frozen=True)
class Injection:
    start: int          # 1-based, inclusive
    end: int            # 1-based, inclusive
    bug_type: str
    approach: str
    verified: bool      # category marker found inside the span
    template: str       # sha256[:16] of normalise_template(span text)


def buglog_path(sol: Path) -> Path:
    return sol.parent / sol.name.replace("buggy_", "BugLog_").replace(".sol", ".csv")


def solidifi_injections(ref: SourceRef) -> list[Injection]:
    sol = ref.abspath
    log = buglog_path(sol)
    if not log.is_file():
        raise FileNotFoundError(f"{ref.path}: no {log.name}")
    lines = sol.read_text(errors="replace").splitlines()
    marker = re.compile(SOLIDIFI_CATEGORIES[ref.category].marker)
    out = []
    with open(log, errors="replace", newline="") as f:
        rows = csv.reader(f)
        next(rows, None)
        for row in rows:
            if not row or not row[0].strip().isdigit():
                continue
            loc, length = int(row[0]), int(row[1])
            span = "\n".join(lines[loc - 1:loc - 1 + length])
            out.append(Injection(
                loc, loc + length - 1,
                row[2].replace("+AC0-", "-"),   # UTF-7 artefact in the logs ("Re+AC0-erntrancy")
                row[3] if len(row) > 3 else "",
                bool(marker.search(span)),
                sha256_bytes(normalise_template(span).encode())[:16],
            ))
    return out


@dataclass(frozen=True)
class Annotation:
    line: int
    category: str
    origin: str         # "vulnerabilities.json" | "inline_comment"


_REPORT_RE = re.compile(r"<yes>\s*<report>\s*([A-Za-z_ ]+)")
# Inline-comment spellings that name a vulnerabilities.json category.
_INLINE_ALIASES = {"unchecked_ll_calls": "unchecked_low_level_calls"}


def _inline_category(raw: str) -> str:
    c = re.sub(r"\s+", "_", raw.strip().lower())
    return _INLINE_ALIASES.get(c, c)


def smartbugs_annotations(ref: SourceRef) -> list[Annotation]:
    out: set[Annotation] = set()
    with open(SMARTBUGS_VULNS) as f:
        for e in json.load(f):
            if e["path"] == str(Path(ref.path).relative_to("data/smartbugs_curated")):
                for v in e["vulnerabilities"]:
                    for line in v["lines"]:
                        out.add(Annotation(int(line), v["category"].lower(), "vulnerabilities.json"))
    lines = ref.abspath.read_text(errors="replace").splitlines()
    for i, line in enumerate(lines, 1):
        m = _REPORT_RE.search(line)
        if m:
            j = i + 1   # the comment tags the next code line
            while j <= len(lines) and (not lines[j - 1].strip() or lines[j - 1].strip().startswith("//")):
                j += 1
            out.add(Annotation(j, _inline_category(m.group(1)), "inline_comment"))
    return sorted(out, key=lambda a: (a.line, a.category, a.origin))


def label_function(ref: SourceRef, start: int, end: int, fn_text: str,
                   truth: list[Injection] | list[Annotation]) -> dict[str, Any]:
    """Source-derived label decision for one function range.

    status: positive | negative | out_of_task | unresolved.
    label is set only for positive (1-3) and negative (0).
    """
    if ref.dataset == "solidifi":
        cat = SOLIDIFI_CATEGORIES[ref.category]
        hit = [i for i in truth if i.start <= end and i.end >= start]
        verified = [i for i in hit if i.verified]
        has_marker = bool(re.search(cat.marker, fn_text))
        ev = {"injections": [asdict(i) for i in hit], "function_has_marker": has_marker}
        if verified and has_marker and len(verified) == len(hit):
            if cat.task_label is None:
                return {"status": "out_of_task", "label": None, "reason": f"injected {cat.directory}",
                        "templates": sorted({i.template for i in verified}), **ev}
            return {"status": "positive", "label": cat.task_label, "reason": f"injected {cat.directory}",
                    "templates": sorted({i.template for i in verified}), **ev}
        if not hit and not has_marker:
            return {"status": "negative", "label": 0, "reason": "no injected span", "templates": [], **ev}
        reason = ("overlaps unverified BugLog span" if hit and len(verified) != len(hit) else
                  "overlaps span but function lacks category marker" if hit else
                  "category marker outside every BugLog span")
        return {"status": "unresolved", "label": None, "reason": reason, "templates": [], **ev}

    hit = [a for a in truth if start <= a.line <= end]
    cats = sorted({a.category for a in hit})
    ev = {"annotations": [asdict(a) for a in hit]}
    if not cats:
        return {"status": "negative", "label": 0, "reason": "no annotated line", "templates": [], **ev}
    task = {SMARTBUGS_TASK_LABEL[c] for c in cats if c in SMARTBUGS_TASK_LABEL}
    other = [c for c in cats if c not in SMARTBUGS_TASK_LABEL]
    if len(task) == 1 and not other:
        return {"status": "positive", "label": task.pop(), "reason": f"annotated {cats[0]}",
                "templates": [], **ev}
    if not task:
        return {"status": "out_of_task", "label": None, "reason": f"annotated {','.join(cats)}",
                "templates": [], **ev}
    return {"status": "unresolved", "label": None,
            "reason": f"annotated with several categories: {','.join(cats)}", "templates": [], **ev}
