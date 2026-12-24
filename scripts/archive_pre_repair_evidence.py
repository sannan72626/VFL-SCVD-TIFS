"""Archive surviving ephemeral run / guard-probe artifacts before the v3 guard repair.

Copies bytes only (never moves, never edits originals). Symlinks are not
reproduced: an alias whose target is itself archived is recorded in the
inventory; any other symlink is dereferenced and its target bytes copied.
Every copied file is hashed at source and destination and the two must match.

Usage:
    python scripts/archive_pre_repair_evidence.py <scratchpad_dir> <dest_dir>
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sources(scratch: Path):
    # (original top-level path, archive-relative destination, purpose)
    return [
        (Path("/tmp/pytest-of-sannan/pytest-0"), "tmp_pytest/pytest-0",
         "pytest basetemp of a session whose tmp dirs all belong to tests/test_v3_federated.py "
         "(see test_dir_attribution); contains the training fixture output v3loop0"),
        (Path("/tmp/pytest-of-sannan/pytest-1"), "tmp_pytest/pytest-1",
         "pytest basetemp of a session spanning several test files (consistent with the historical "
         "full-suite run; see test_dir_attribution); contains the training fixture output v3loop0"),
        (Path("/tmp/pytest-of-sannan/pytest-current"), "tmp_pytest/pytest-current",
         "pytest alias symlink"),
        (scratch / "pt_probe", "scratchpad/pt_probe",
         "audit probe of the loop_run fixture (driven via probe.py); contains v3loop0"),
        (scratch / "preflight", "scratchpad/preflight",
         "controlled pre-flight runs: pf1 (base lr 1e-3), pf_lr0.01, pf_lr0.03 (2 rounds each, no selection)"),
        (scratch / "audit_scratch", "scratchpad/audit_scratch",
         "training-readiness audit guard probes on copies of official round-1 artifacts "
         "(all_ok / all_missing / all_wrong evidence_status) and lifecycle-store probe (lc*.json)"),
        (scratch / "probe.py", "scratchpad/probe.py", "84-byte helper used to import the fixture module"),
        (scratch / "ts_overlay", "scratchpad/ts_overlay",
         "PYTHONPATH overlay used by every scratch/pytest invocation in this session"),
    ]


def is_within(p: Path, roots) -> Path | None:
    for r in roots:
        try:
            p.relative_to(r)
            return r
        except ValueError:
            pass
    return None


def main(scratch: str, dest: str) -> int:
    scratch = Path(scratch)
    dest = Path(dest)
    if dest.exists():
        print(f"refusing: {dest} exists", file=sys.stderr)
        return 2
    srcs = sources(scratch)
    real_roots = {s.resolve(): rel for s, rel, _ in srcs if s.exists() and not s.is_symlink()}
    files, aliases, missing_top = [], [], []
    mismatches = []

    def archive_rel_for(resolved: Path) -> str | None:
        r = is_within(resolved, list(real_roots))
        if r is None:
            return None
        return str(Path(real_roots[r]) / resolved.relative_to(r))

    def copy_file(src: Path, dst: Path, original: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst, follow_symlinks=True)
        a, b = sha256(src), sha256(dst)
        if a != b:
            mismatches.append(str(original))
        files.append({"original_path": str(original), "resolved_path": str(src.resolve()),
                      "archive_path": str(dst.relative_to(dest)), "bytes": dst.stat().st_size,
                      "sha256": b, "source_sha256": a})

    def record_link(p: Path):
        target = Path(os.readlink(p))
        resolved = p.resolve()
        arch = archive_rel_for(resolved)
        aliases.append({"alias_path": str(p), "link_text": str(target), "resolved_path": str(resolved),
                        "resolved_archive_path": arch, "dereferenced_copy": arch is None})
        return resolved, arch

    dest.mkdir(parents=True)
    for top, rel, _purpose in srcs:
        if not top.exists() and not top.is_symlink():
            missing_top.append(str(top))
            continue
        if top.is_symlink():
            resolved, arch = record_link(top)
            if arch is None:  # dereference into the archive
                if resolved.is_dir():
                    for dp, _dn, fn in os.walk(resolved):
                        for f in fn:
                            s = Path(dp) / f
                            copy_file(s, dest / rel / s.relative_to(resolved), top / s.relative_to(resolved))
                else:
                    copy_file(resolved, dest / rel, top)
            continue
        if top.is_file():
            copy_file(top, dest / rel, top)
            continue
        for dp, dn, fn in os.walk(top, followlinks=False):
            dpp = Path(dp)
            for name in list(dn) + fn:
                p = dpp / name
                if p.is_symlink():
                    resolved, arch = record_link(p)
                    if arch is None:
                        if resolved.is_dir():
                            for dp2, _d2, fn2 in os.walk(resolved):
                                for f in fn2:
                                    s = Path(dp2) / f
                                    copy_file(s, dest / rel / p.relative_to(top) / s.relative_to(resolved),
                                              p / s.relative_to(resolved))
                        else:
                            copy_file(resolved, dest / rel / p.relative_to(top), p)
                elif p.is_file():
                    copy_file(p, dest / rel / p.relative_to(top), p)

    # ---- attribute pytest tmp dirs to test functions (pytest truncates names to 30 chars)
    test_funcs = {}
    for tf in sorted((ROOT / "tests").glob("test_*.py")):
        for m in re.finditer(r"^def (test_\w+)\(", tf.read_text(), re.M):
            test_funcs.setdefault(m.group(1), []).append(tf.name)
    attribution = {}
    for top in (Path("/tmp/pytest-of-sannan/pytest-0"), Path("/tmp/pytest-of-sannan/pytest-1")):
        rows = {}
        for d in sorted(top.iterdir()):
            if d.is_symlink() or not d.is_dir():
                continue
            stem = re.sub(r"\d+$", "", d.name)
            hits = sorted({f for fn, fs in test_funcs.items() if fn[:30] == stem[:30] for f in fs})
            if not hits and stem == "v3loop":
                hits = ["tests/test_v3_federated.py (fixture loop_run, tmp_path_factory 'v3loop')"]
            rows[d.name] = hits or ["unattributed"]
        attribution[top.name] = {"dirs": rows,
                                 "test_files": sorted({h for v in rows.values() for h in v})}

    # ---- run directories (contain run_provenance.json)
    expected = {
        "config": ["config_used.yaml"], "provenance": ["run_provenance.json"],
        "logs": ["logs/simulation.log"],
        "ledgers": ["results/chain_ledger.json", "results/verification_log.json", "results/vuln_lifecycle.json"],
        "metrics": ["results/final_metrics.json", "results/round_metrics.csv"],
        "checkpoints": ["results/artifacts/global_model_final.pt", "results/artifacts/global_model_selected.pt"],
        "prediction_records": ["results/prediction_records.jsonl"],
    }
    smoke_cfg = ROOT / "v3_integration/configs/smoke_fgat_v3_fedavg.yaml"
    run_dirs = []
    durable = [ROOT / "v3_integration/runs/v3_smoke_fgat_v3_fedavg",
               ROOT / "v3_integration/runs/v3_smoke_fgat_v3_fedavg_final"]
    eph = sorted({Path(f["resolved_path"]).parent for f in files
                  if Path(f["resolved_path"]).name == "run_provenance.json"})
    alias_by_target = {}
    for a in aliases:
        alias_by_target.setdefault(a["resolved_path"], []).append(a["alias_path"])
    for d in durable + eph:
        prov = json.loads((d / "run_provenance.json").read_text())
        present, absent = {}, {}
        for cat, rels in expected.items():
            present[cat] = [r for r in rels if (d / r).is_file()]
            absent[cat] = [r for r in rels if not (d / r).is_file()]
        present["round_artifacts"] = sorted(p.name for p in (d / "results/artifacts").glob("round*"))
        ck_missing = [k for k, v in (prov.get("checkpoints") or {}).items()
                      if isinstance(v, dict) and v.get("checkpoint") and not Path(v["checkpoint"]).is_file()]
        ck_mismatch = [k for k, v in (prov.get("checkpoints") or {}).items()
                       if isinstance(v, dict) and v.get("checkpoint") and Path(v["checkpoint"]).is_file()
                       and v.get("checkpoint_sha256") and sha256(Path(v["checkpoint"])) != v["checkpoint_sha256"]]
        src = prov["source"]
        run_dirs.append({
            "original_path": str(d), "resolved_path": str(d.resolve()),
            "aliases": sorted(alias_by_target.get(str(d.resolve()), [])
                              + alias_by_target.get(str(d.resolve().parent), [])),
            "persistence": "repository (durable, not copied)" if d in durable else "ephemeral (archived)",
            "archive_path": archive_rel_for(d.resolve()),
            "experiment_name": prov.get("experiment_name"),
            "config_used_sha256": sha256(d / "config_used.yaml") if (d / "config_used.yaml").is_file() else None,
            "config_resolved_canonical_sha256": canon(prov.get("config_resolved")),
            "config_identical_to_smoke_yaml_bytes": (d / "config_used.yaml").read_bytes() == smoke_cfg.read_bytes()
            if (d / "config_used.yaml").is_file() else None,
            "source": {"git_head": src.get("git_head"), "dirty": src.get("dirty"),
                       "source_diff_sha256": src.get("source_diff_sha256"),
                       "snapshot_sha256": src.get("snapshot_sha256"),
                       "files_hashed": len(src.get("files") or {})},
            "model_architecture_identity_sha256": canon((prov.get("model") or {}).get("architecture_identity")),
            "present": present, "expected_but_absent": {k: v for k, v in absent.items() if v},
            "provenance_checkpoints_missing_on_disk": ck_missing,
            "provenance_checkpoint_hash_mismatch": ck_mismatch,
        })

    inv = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": "scripts/archive_pre_repair_evidence.py",
        "tool_sha256": sha256(Path(__file__)),
        "policy": "bytes copied (shutil.copy2, symlinks followed); originals untouched; alias symlinks "
                  "recorded, not reproduced; nothing regenerated; historical provenance not rewritten "
                  "(absolute paths inside archived files still name the original /tmp locations)",
        "sources": [{"original_path": str(s), "archive_path": rel, "purpose": p,
                     "exists": s.exists() or s.is_symlink(), "is_symlink": s.is_symlink()} for s, rel, p in srcs],
        "missing_top_level_sources": missing_top,
        "copy_hash_mismatches": mismatches,
        "aliases": aliases,
        "test_dir_attribution": attribution,
        "run_directories": run_dirs,
        "run_directory_count": {
            "total": len(run_dirs),
            "durable": sum(1 for r in run_dirs if r["persistence"].startswith("repository")),
            "ephemeral": sum(1 for r in run_dirs if r["persistence"].startswith("ephemeral")),
        },
        "file_count": len(files), "total_bytes": sum(f["bytes"] for f in files),
        "files": files,
    }
    (dest / "inventory.json").write_text(json.dumps(inv, indent=1, sort_keys=False) + "\n")
    with open(dest / "SHA256SUMS", "w") as fh:
        for f in sorted(files, key=lambda x: x["archive_path"]):
            fh.write(f"{f['sha256']}  {f['archive_path']}\n")
    print(json.dumps({"files": len(files), "bytes": inv["total_bytes"], "aliases": len(aliases),
                      "mismatches": len(mismatches), "missing_top": missing_top,
                      "run_dirs": inv["run_directory_count"]}, indent=1))
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
