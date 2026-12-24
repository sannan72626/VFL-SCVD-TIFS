"""Re-verify pre-existing checksum inventories against the current bytes (read-only).

Every inventory checked here was written before the v3 guard repair; this
script creates no new baseline. For each inventory it reports the number of
entries, matches, mismatches and missing files, plus files that exist now
under the inventory's directories but are not listed (informational only).
Modification times are not used.

Usage: python scripts/v3_closure_verify_inventories.py OUT.json
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (inventory file, base directory its paths are relative to, what it protects)
INVENTORIES = [
    ("provenance/phase2j_post/checkpoints_sha256.txt", ".", "checkpoints and graph datasets"),
    ("provenance/phase2j_post/outputs_logs_configs_sha256.txt", ".", "outputs/, logs/, configs/"),
    ("provenance/phase2j_post/manuscript_sha256.txt", ".", "manuscript (VFL_T_IFS_SANNAN/)"),
    ("provenance/phase2j_post/reports_splits_phase_outputs_sha256.txt", ".", "phase reports, splits, phase outputs"),
    ("provenance/phase2j_post/graph_records_sha256.txt", ".", "graph build records"),
    ("provenance/phase2j_post/external_raw_sha256.txt", ".", "external raw data"),
    ("provenance/v3_integration_pre/configs_sha256.txt", ".", "configs at v3 integration start"),
    ("provenance/v3_integration_pre/splits_and_v3_graphs_sha256.txt", ".", "splits and v3 graph files"),
    ("provenance/v3_guard_repair_pre/configs_sha256.txt", ".", "configs at guard-repair start"),
    ("provenance/v3_guard_repair_pre/splits_fgat_v3_sha256.txt", ".", "fgat_v3 split files at guard-repair start"),
    ("provenance/phase2b_pre/protected_artifacts_sha256.txt", ".", "protected artifacts at Phase 2B start (incl. phase2a/runs)"),
    ("provenance/model_binding_pre/MANIFEST_sha256.txt", "provenance/model_binding_pre", "model-binding pre snapshot"),
    ("provenance/model_binding_post/MANIFEST_sha256.txt", "provenance/model_binding_post", "model-binding post snapshot"),
    ("provenance/pre_repair_evidence/SHA256SUMS", "provenance/pre_repair_evidence", "pre-repair evidence archive"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse(inv: Path) -> list[tuple[str, str]]:
    rows = []
    for line in inv.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line[:64], line[66:] if line[64:66] in ("  ", " *") else line[65:]
        rows.append((digest, name[2:] if name.startswith("./") else name))
    return rows


def check(inv_rel: str, base_rel: str, what: str) -> dict:
    inv = ROOT / inv_rel
    base = ROOT / base_rel
    rows = parse(inv)

    def one(row):
        digest, name = row
        p = base / name
        if not p.is_file():
            return name, "missing", None
        got = sha256(p)
        return name, ("ok" if got == digest else "mismatch"), got

    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(one, rows))
    listed = {name for _, name in rows}
    dirs = sorted({os.path.dirname(n) for n in listed if os.path.dirname(n)})
    unlisted = []
    for d in dirs:
        dp = base / d
        if dp.is_dir():
            for e in os.scandir(dp):
                rel = os.path.join(d, e.name)
                if e.is_file(follow_symlinks=False) and rel not in listed:
                    unlisted.append(rel)
    mism = [{"path": n, "expected": dg, "actual": g} for (dg, _), (n, s, g) in zip(rows, results)
            if s == "mismatch"]
    return {
        "inventory": inv_rel, "inventory_sha256": sha256(inv), "protects": what,
        "base": base_rel, "entries": len(rows),
        "ok": sum(s == "ok" for _, s, _ in results),
        "mismatch": len(mism), "missing": sum(s == "missing" for _, s, _ in results),
        "mismatches": mism,
        "missing_paths": [n for n, s, _ in results if s == "missing"],
        "unlisted_files_in_listed_dirs": len(unlisted),
        "unlisted_examples": sorted(unlisted)[:20],
    }


def main(out: str) -> None:
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    report = {"method": "sha256 of current bytes vs pre-existing inventory; mtimes not used",
              "results": [check(*spec) for spec in INVENTORIES]}
    with open(out, "x") as fh:
        json.dump(report, fh, indent=1)
    for r in report["results"]:
        print(f"{r['inventory']}: entries={r['entries']} ok={r['ok']} mismatch={r['mismatch']} "
              f"missing={r['missing']} unlisted={r['unlisted_files_in_listed_dirs']}")


if __name__ == "__main__":
    main(sys.argv[1])
