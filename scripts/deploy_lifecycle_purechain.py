"""Deploy VulnLifecycle.sol on PureChain and replay lifecycle events
from a completed E1_lifecycle run.

Usage:
    python scripts/deploy_lifecycle_purechain.py [experiment_name]
    python scripts/deploy_lifecycle_purechain.py E1_lifecycle  (default)

Requires PURECHAIN_PRIVATE_KEY environment variable.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.lifecycle import LifecycleState
from src.purechain_adapter import PureChainAdapter


def main() -> None:
    exp_name = sys.argv[1] if len(sys.argv) > 1 else "E1_lifecycle"
    lifecycle_path = os.path.join("outputs", exp_name, "results", "vuln_lifecycle.json")

    if not os.path.exists(lifecycle_path):
        print(f"[ERROR] {lifecycle_path} not found. Run E1_lifecycle first.")
        sys.exit(1)

    private_key = os.environ.get("PURECHAIN_PRIVATE_KEY", "")
    if not private_key:
        print("[ERROR] PURECHAIN_PRIVATE_KEY env var not set.")
        sys.exit(1)

    with open(lifecycle_path) as f:
        raw = json.load(f)

    print(f"Loaded {len(raw)} lifecycle entries from {lifecycle_path}")

    out_dir = "outputs/E1_purechain_lifecycle"
    os.makedirs(out_dir, exist_ok=True)

    adapter = PureChainAdapter(
        network="testnet",
        private_key=private_key,
        quorum=3,
        contract_registry_path=os.path.join(out_dir, "deployed_contracts.json"),
    )
    adapter.deploy(force_redeploy=True)
    adapter.deploy_lifecycle()

    print(f"VulnLifecycle deployed at: {adapter.contracts['vuln_lifecycle'].address}")

    reported = verified = patched = closed = 0

    for entry_id, entry in raw.items():
        state = entry["state"]
        contract_hash = entry["contract_hash"]
        evidence_hash = (
            entry["evidence_hash"]
            or hashlib.sha256(contract_hash.encode()).hexdigest()
        )
        round_ = entry["round"]

        on_chain_id = adapter.report_vuln(
            contract_hash=contract_hash,
            vuln_class=entry["vuln_class"],
            evidence_hash=evidence_hash,
            round_=round_,
            confidence=entry["confidence"],
        )
        reported += 1
        print(f"  Reported {on_chain_id[:12]}… (class={entry['vuln_class']}, round={round_})")

        if state in (LifecycleState.VERIFIED, LifecycleState.PATCHED, LifecycleState.CLOSED):
            adapter.verify_vuln(on_chain_id, entry.get("quorum_count", 3))
            verified += 1

        if state in (LifecycleState.PATCHED, LifecycleState.CLOSED):
            ph = entry.get("patched_hash") or hashlib.sha256(
                f"patched_{contract_hash}".encode()
            ).hexdigest()
            adapter.patch_vuln(on_chain_id, ph)
            patched += 1

        if state == LifecycleState.CLOSED:
            ah = entry.get("audit_hash") or hashlib.sha256(
                f"audit_{on_chain_id}".encode()
            ).hexdigest()
            adapter.close_vuln(on_chain_id, ah)
            closed += 1

    print(f"\nReplayed: reported={reported}  verified={verified}  "
          f"patched={patched}  closed={closed}")

    summary = {
        "experiment_name": "E1_purechain_lifecycle",
        "source_experiment": exp_name,
        "vuln_lifecycle_address": adapter.contracts["vuln_lifecycle"].address,
        "total_entries": reported,
        "verified": verified,
        "patched": patched,
        "closed": closed,
    }
    out_path = os.path.join(out_dir, "lifecycle_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {out_path}")


if __name__ == "__main__":
    main()
