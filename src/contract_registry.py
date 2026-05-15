"""Persist and reload deployed PureChain contract addresses.

A single JSON file maps contract name -> on-chain address. Subsequent
adapter instances attach to the same contracts rather than redeploying,
so the on-chain audit trail accumulates across FL runs.
"""

from __future__ import annotations

import json
import os

DEFAULT_PATH = "outputs/deployed_contracts.json"


def save_addresses(addresses: dict[str, str], path: str = DEFAULT_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(addresses, f, indent=2)


def load_addresses(path: str = DEFAULT_PATH) -> dict[str, str] | None:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)
