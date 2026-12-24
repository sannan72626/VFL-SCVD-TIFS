"""Simulate patching workflow: for all VERIFIED entries from rounds 1-7,
call patch_vuln then close_vuln, then print final lifecycle summary.

The patched and audit hashes are SYNTHETIC (hashes of fixed strings, no
patched contract or audit exists). The script works on a copy
(vuln_lifecycle_simulated_patch.json) and never modifies the experiment's
vuln_lifecycle.json.

Usage:
    python scripts/simulate_patch.py [experiment_name]
    python scripts/simulate_patch.py E1_lifecycle  (default)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.lifecycle import MockLifecycleChain, LifecycleState


def main() -> None:
    exp_name = sys.argv[1] if len(sys.argv) > 1 else "E1_lifecycle"
    lifecycle_path = os.path.join("outputs", exp_name, "results", "vuln_lifecycle.json")

    if not os.path.exists(lifecycle_path):
        print(f"[ERROR] {lifecycle_path} not found. Run E1_lifecycle first.")
        sys.exit(1)

    sim_path = os.path.join(os.path.dirname(lifecycle_path), "vuln_lifecycle_simulated_patch.json")
    if os.path.exists(sim_path):
        print(f"[ERROR] {sim_path} already exists; refusing to overwrite it.")
        sys.exit(1)
    shutil.copyfile(lifecycle_path, sim_path)
    lifecycle = MockLifecycleChain(sim_path)

    print(f"Loaded {len(lifecycle.entries)} entries from {lifecycle_path} (working on {sim_path})")
    print(f"Before patch: {lifecycle.summary()}")

    patched = 0
    closed = 0
    for entry_id, entry in list(lifecycle.entries.items()):
        if entry.state == LifecycleState.VERIFIED and entry.round <= 7:
            fake_new_hash = hashlib.sha256(
                f"patched_{entry.contract_hash}".encode()
            ).hexdigest()
            lifecycle.patch_vuln(entry_id, fake_new_hash)
            patched += 1

            audit_hash = hashlib.sha256(
                f"audit_{entry_id}".encode()
            ).hexdigest()
            lifecycle.close_vuln(entry_id, audit_hash)
            closed += 1

    print(f"Patched and closed {patched} entries from rounds 1-7.")
    print(f"After patch: {lifecycle.summary()}")


if __name__ == "__main__":
    main()
