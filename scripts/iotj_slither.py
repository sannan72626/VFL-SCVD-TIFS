"""E4 C3: Slither on every source file containing a pooled CV test function (PROTOCOL.md §6).

solc: chosen from the file's pragma among installed solc-select binaries (first that
compiles). Detectors run: reentrancy-{eth,no-eth,benign,events,unlimited-gas} -> class 1,
timestamp -> class 3. A function is flagged for a class if a finding of a mapped detector
has a source element whose byte offset lies in the function's [start_byte, end_byte).
Output: iotj_experiments/results/slither/{per_file.json, function_flags.jsonl}
"""
from __future__ import annotations
import json, re, subprocess, sys, tempfile, time
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
ART = Path.home() / ".solc-select/artifacts"
DETS = {"reentrancy-eth": 1, "reentrancy-no-eth": 1, "reentrancy-benign": 1, "reentrancy-events": 1,
        "reentrancy-unlimited-gas": 1, "timestamp": 3}
INSTALLED = sorted([p.name[5:] for p in ART.iterdir() if p.name.startswith("solc-")],
                   key=lambda v: tuple(int(x) for x in v.split(".")))


def candidates(pragma: str) -> list[str]:
    m = re.findall(r"0\.(\d+)\.(\d+)", pragma or "")
    order = []
    if m:
        minor, patch = int(m[0][0]), int(m[0][1])
        exact = re.fullmatch(r"\s*=?\s*0\.\d+\.\d+\s*", pragma or "") is not None
        same = [v for v in INSTALLED if int(v.split(".")[1]) == minor and int(v.split(".")[2]) >= patch]
        same = sorted(same, key=lambda v: -int(v.split(".")[2]))
        if exact:
            same = [v for v in same if v == f"0.{minor}.{patch}"] + same
        order += same
        if "<0.6" in (pragma or "").replace(" ", "") or ">=" in (pragma or ""):
            order += [v for v in reversed(INSTALLED) if v.startswith("0.5.")]
    order += ["0.4.26", "0.4.24", "0.5.17", "0.6.12", "0.7.6", "0.8.35"]
    seen, out = set(), []
    for v in order:
        if v in INSTALLED and v not in seen:
            seen.add(v); out.append(v)
    return out


def main() -> int:
    out_dir = ROOT / "iotj_experiments/results/slither"
    out_dir.mkdir(parents=True, exist_ok=True)
    F = {f["function_id"]: f for f in json.loads((ROOT / "data/function_graphs_v3/functions.json").read_text())}
    tests = []
    for k in range(5):
        for e in json.loads((ROOT / f"iotj_experiments/splits/cv5_fold{k}/test.json").read_text())["entries"]:
            tests.append({**e, "fold": k})
    by_file = defaultdict(list)
    for e in tests:
        by_file[F[e["function_id"]]["path"]].append(e)
    per_file, flags = {}, {}
    for i, (path, es) in enumerate(sorted(by_file.items())):
        pragma = F[es[0]["function_id"]]["pragma"]
        rec = {"path": path, "pragma": pragma, "n_test_functions": len(es), "attempts": []}
        for v in candidates(pragma):
            with tempfile.TemporaryDirectory() as td:
                jf = Path(td) / "out.json"
                t0 = time.time()
                p = subprocess.run(["slither", str(ROOT / path), "--solc", str(ART / f"solc-{v}" / f"solc-{v}"),
                                    "--detect", ",".join(DETS), "--json", str(jf)],
                                   cwd=td, capture_output=True, text=True, timeout=300)
                dt = time.time() - t0
                ok = jf.exists() and json.loads(jf.read_text()).get("success")
                rec["attempts"].append({"solc": v, "ok": bool(ok), "sec": round(dt, 2)})
                if ok:
                    res = json.loads(jf.read_text())
                    rec["solc"] = v
                    findings = []
                    for d in res.get("results", {}).get("detectors", []):
                        if d["check"] not in DETS:
                            continue
                        offs = [el["source_mapping"]["start"] for el in d.get("elements", [])
                                if el.get("source_mapping", {}).get("start") is not None]
                        findings.append({"check": d["check"], "offsets": offs, "impact": d.get("impact")})
                    rec["findings"] = findings
                    break
        per_file[path] = rec
        for e in es:
            f = F[e["function_id"]]
            cls = set()
            for fd in rec.get("findings", []):
                if any(f["start_byte"] <= o < f["end_byte"] for o in fd["offsets"]):
                    cls.add(DETS[fd["check"]])
            flags[e["function_id"]] = {"function_id": e["function_id"], "label": e["label"], "fold": e["fold"],
                                       "family_id": e["family_id"], "unit": e["unit"],
                                       "analysed": "solc" in rec, "flag_reentrancy": 1 in cls,
                                       "flag_timestamp": 3 in cls}
        print(i, path, rec.get("solc"), len(rec.get("findings", [])), flush=True)
    (out_dir / "per_file.json").write_text(json.dumps(per_file, indent=1))
    with open(out_dir / "function_flags.jsonl", "w") as fh:
        for r in flags.values():
            fh.write(json.dumps(r) + "\n")
    print("files", len(per_file), "compiled", sum("solc" in r for r in per_file.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
