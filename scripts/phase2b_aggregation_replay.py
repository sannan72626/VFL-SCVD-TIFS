"""Deterministic aggregation verification on a fixed submitted transcript (Phase 2B).

    env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B scripts/phase2b_aggregation_replay.py

This is NOT repeated training. It takes the client artifacts and ledger that
the Phase 2A r2 smoke run already submitted, replays each round on a fresh mock
chain in a temporary copy, and has independent Validator instances recompute
the FedAvg aggregate from the committed artifacts. Every recomputation must
reproduce the posted global hash, and repeated recomputations must agree
bit for bit. The transcript itself is only read (its file hashes are checked
before and after). No transaction is sent; no model is trained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from phase2a_smoke import replay_chain  # noqa: E402
from src.validator import Validator  # noqa: E402


def tree_hashes(d: Path) -> dict[str, str]:
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="phase2a/runs/phase2a_smoke_fgat_fedavg_r2")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="phase2b/aggregation_replay.json")
    args = ap.parse_args()
    run = ROOT / args.run
    out = ROOT / args.out
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    results = run / "results"
    before = tree_hashes(results)
    ledger = json.loads((results / "chain_ledger.json").read_text())
    rounds = sorted({g["round"] for g in ledger["globals"]})

    record = {"transcript": args.run, "transcript_files": len(before),
              "kind": "deterministic aggregation verification on a fixed transcript "
                      "(not repeated training)", "rounds": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for r in rounds:
            posted = next(g for g in ledger["globals"] if g["round"] == r)
            verdicts = []
            for k in range(args.repeats):
                d = Path(tmp) / f"round{r}_rep{k}"
                shutil.copytree(results / "artifacts", d)
                chain = replay_chain(ledger, r, d / "ledger.json")
                v = Validator(f"replay_validator_{k}", str(d), require_metadata=True).verify_round(
                    r, chain)
                verdicts.append({"verdict": v.verdict, "reason": v.reason,
                                 "recomputed_hash": v.recomputed_hash,
                                 "weights_source": v.weights_source})
            record["rounds"][str(r)] = {
                "posted_global_hash": posted["global_model_hash"],
                "aggregation_rule": posted["aggregation_rule"],
                "posted_weights": posted["weights"],
                "verdicts": verdicts,
                "all_ok": all(v["verdict"] == "OK" for v in verdicts),
                "recomputations_identical": len({v["recomputed_hash"] for v in verdicts}) == 1,
                "matches_posted": all(v["recomputed_hash"] == posted["global_model_hash"]
                                      for v in verdicts),
            }
    record["transcript_unchanged"] = tree_hashes(results) == before
    record["passed"] = record["transcript_unchanged"] and all(
        x["all_ok"] and x["recomputations_identical"] and x["matches_posted"]
        for x in record["rounds"].values())
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(record, f, indent=1)
    print(json.dumps({k: v for k, v in record.items() if k != "rounds"}, indent=1))
    for r, x in record["rounds"].items():
        print(r, x["aggregation_rule"], x["all_ok"], x["recomputations_identical"], x["matches_posted"])


if __name__ == "__main__":
    main()
