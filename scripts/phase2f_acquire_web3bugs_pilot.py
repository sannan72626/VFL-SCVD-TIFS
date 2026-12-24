"""Acquire the Phase 2F Web3Bugs pilot into a versioned, read-only raw store.

    python3 -I -B scripts/phase2f_acquire_web3bugs_pilot.py <quarantine_dir>

Downloads (or reuses, if already present in <quarantine_dir>) the vulnerable
.sol files and the build configs named in PILOT from
github.com/ZhangZhuoSJTU/Web3Bugs at a pinned commit. Nothing downloaded is
executed or imported: .sol files are read as bytes for their SPDX header and
pragma, and configs are read as text for compiler versions only.

Licence policy: the Web3Bugs repository is MIT, but each contest's code keeps
its own licence. A .sol file is copied into the raw store only if its own SPDX
identifier is in PERMISSIVE_OR_OSI; anything else (BUSL-1.1, UNLICENSED, a
proprietary notice, no header) is recorded as blocked and not stored. Build
configs are not stored (no file-level licence); their sha256, URL and compiler
lines are recorded instead.

Writes data/external_raw/web3bugs/<commit>/{contracts/...,PROVENANCE.json,SHA256SUMS}
and makes the commit directory read-only. Refuses to overwrite a stored file
whose bytes differ.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "ZhangZhuoSJTU/Web3Bugs"
COMMIT = "fd8544e84f0d6cea4b4d6a44ee62d8f7623648f4"
COMMIT_DATE = "2025-06-19T06:26:27Z"
RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/"
STORE = ROOT / "data" / "external_raw" / "web3bugs" / COMMIT

# Files already in the store before this script (repository licence, metadata, reports).
METADATA = ["LICENSE", "README.md", "docs/standard.md", "results/bugs.csv", "results/contests.csv"] + [
    f"reports/{c}.md" for c in (3, 8, 14, 17, 23, 29, 35, 36, 42, 49, 62, 67, 75, 89, 90, 97,
                                 104, 106, 107, 145, 192, 193)]

PILOT_SOL = """
contracts/3/contracts/MarginRouter.sol
contracts/8/nftx-protocol-v2/contracts/solidity/token/ERC20FlashMintUpgradeable.sol
contracts/14/contracts/yield-source/YearnV2YieldSource.sol
contracts/17/contracts/insurance/Exposure.sol
contracts/17/contracts/pnl/PnL.sol
contracts/17/contracts/pools/oracle/Buoy3Pool.sol
contracts/23/contracts/external/governance/GovernorAlpha.sol
contracts/29/trident/contracts/pool/IndexPool.sol
contracts/29/trident/contracts/pool/HybridPool.sol
contracts/35/trident/contracts/pool/concentrated/ConcentratedLiquidityPool.sol
contracts/36/contracts/contracts/Auction.sol
contracts/42/projects/mochi-core/contracts/vault/MochiVault.sol
contracts/42/projects/mochi-core/contracts/liquidator/DutchAuctionLiquidator.sol
contracts/49/contracts/collateral/OverlayV1OVLCollateral.sol
contracts/62/Streaming/src/Locke.sol
contracts/67/sandclock/contracts/Vault.sol
contracts/75/xdefi-distribution/contracts/XDEFIDistribution.sol
contracts/89/contracts/legos/Governable.sol
contracts/90/contracts/UniswapV2PriceOracle.sol
contracts/97/contracts/hyphen/LiquidityProviders.sol
contracts/104/core-contracts/contracts/CoreCollection.sol
contracts/104/core-contracts/contracts/ERC721Payable.sol
contracts/106/contracts/NFTLoanFacilitator.sol
contracts/107/contracts/vaults/yVault/yVault.sol
contracts/107/contracts/vaults/NFTVault.sol
contracts/145/contracts/wrapper/NameWrapper.sol
contracts/192/contracts/utils/TradingLibrary.sol
contracts/192/contracts/Position.sol
contracts/192/contracts/Trading.sol
contracts/193/src/Pair.sol
""".split()

PILOT_LICENCE_FILES = """
contracts/23/LICENSE
contracts/29/trident/LICENSE.txt
contracts/35/trident/LICENSE.txt
contracts/62/Streaming/LICENSE
contracts/97/LICENSE
""".split()

PILOT_CONFIGS = """
contracts/8/nftx-protocol-v2/hardhat.config.js
contracts/17/hardhat.config.js
contracts/23/brownie-config.yaml
contracts/29/trident/hardhat.config.ts
contracts/35/trident/hardhat.config.ts
contracts/36/contracts/hardhat.config.ts
contracts/42/projects/mochi-core/hardhat.config.ts
contracts/49/brownie-config.yaml
contracts/67/sandclock/hardhat.config.ts
contracts/75/xdefi-distribution/hardhat.config.js
contracts/89/hardhat.config.js
contracts/97/hardhat.config.ts
contracts/104/core-contracts/hardhat.config.js
contracts/106/hardhat.config.js
contracts/106/foundry.toml
contracts/107/hardhat.config.ts
contracts/145/hardhat.config.ts
contracts/192/hardhat.config.js
contracts/193/foundry.toml
contracts/36/contracts/package.json
contracts/67/sandclock/package.json
""".split()

PERMISSIVE_OR_OSI = {
    "MIT", "Unlicense", "CC0-1.0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "MPL-2.0",
    "GPL-2.0-or-later", "GPL-3.0", "GPL-3.0-only", "GPL-3.0-or-later",
    "LGPL-3.0", "LGPL-3.0-only", "LGPL-3.0-or-later",
    "AGPL-3.0", "AGPL-3.0-only", "AGPL-3.0-or-later",
    "AGPLv3",  # non-canonical spelling of AGPL-3.0 (contest 17); unambiguous
}
# Licence files stored alongside eligible code (GPL/MIT texts); 62's is BUSL and is not stored.
STORE_LICENCE_FILES = {"contracts/23/LICENSE", "contracts/29/trident/LICENSE.txt",
                       "contracts/35/trident/LICENSE.txt", "contracts/97/LICENSE"}

SPDX_RE = re.compile(rb"SPDX-License-Identifier:\s*([^\r\n*]*?)\s*(?:\*/)?\s*$", re.M)
PRAGMA_RE = re.compile(rb"^\s*pragma\s+solidity\s+([^;]+);", re.M)
CONFIG_VERSION_RE = re.compile(r"""(?:version|solc)\s*[:=]\s*['"]?(\d+\.\d+\.\d+)['"]?""")
NPM_LICENSE_RE = re.compile(r'"license"\s*:\s*"([^"]+)"')


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch(path: str, quarantine: Path) -> bytes:
    q = quarantine / path
    if not q.exists():
        q.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(RAW + path, timeout=60) as r:
            q.write_bytes(r.read())
    return q.read_bytes()


def store(path: str, data: bytes) -> None:
    dst = STORE / path
    if dst.exists():
        if dst.read_bytes() != data:
            sys.exit(f"{dst} exists with different bytes; refusing to overwrite")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "xb") as f:
        f.write(data)


def make_read_only(top: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(top):
        for n in filenames:
            p = Path(dirpath, n)
            p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    for dirpath, dirnames, filenames in os.walk(top, topdown=False):
        p = Path(dirpath)
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    quarantine = Path(sys.argv[1]).resolve()
    if ROOT in quarantine.parents:
        sys.exit("quarantine must be outside the repository")
    if (STORE / "PROVENANCE.json").exists():
        sys.exit(f"{STORE}/PROVENANCE.json exists; the store is frozen")

    files, blocked, configs, licences = [], [], [], []
    for path in METADATA:
        data = (STORE / path).read_bytes()
        files.append({"path": path, "url": RAW + path, "sha256": sha256(data), "bytes": len(data),
                      "kind": "metadata" if not path.startswith("reports/") else "audit_report",
                      "licence": "MIT (Web3Bugs repository); report text is Code4rena's, reproduced by Web3Bugs"})

    for path in PILOT_SOL:
        data = fetch(path, quarantine)
        m = SPDX_RE.search(data)
        spdx = m.group(1).decode("utf-8", "replace").strip() if m else None
        pragma = [p.decode().strip() for p in PRAGMA_RE.findall(data)]
        rec = {"path": path, "url": RAW + path, "sha256": sha256(data), "bytes": len(data),
               "spdx": spdx, "pragma": pragma, "contest": path.split("/")[1]}
        if spdx in PERMISSIVE_OR_OSI:
            store(path, data)
            files.append({**rec, "kind": "contract_source", "licence": spdx})
        else:
            blocked.append({**rec, "reason": "no SPDX header" if spdx is None
                            else f"SPDX '{spdx}' is not an open-source licence; not stored"})

    for path in PILOT_LICENCE_FILES:
        data = fetch(path, quarantine)
        rec = {"path": path, "url": RAW + path, "sha256": sha256(data), "bytes": len(data),
               "first_line": data.decode("utf-8", "replace").strip().splitlines()[0].strip()}
        if path in STORE_LICENCE_FILES:
            store(path, data)
            files.append({**rec, "kind": "licence_text"})
        licences.append({**rec, "stored": path in STORE_LICENCE_FILES})

    for path in PILOT_CONFIGS:
        data = fetch(path, quarantine)
        text = data.decode("utf-8", "replace")
        configs.append({"path": path, "url": RAW + path, "sha256": sha256(data), "stored": False,
                        "solc_versions": sorted(set(CONFIG_VERSION_RE.findall(text))),
                        "npm_license_field": NPM_LICENSE_RE.findall(text)})

    doc = {"source": f"https://github.com/{REPO}", "commit": COMMIT, "commit_date": COMMIT_DATE,
           "repository_licence": "MIT (LICENSE, Copyright (c) 2025 Zhuo Zhang)",
           "retrieved_via": "raw.githubusercontent.com at the pinned commit",
           "licence_policy": "store a .sol file only if its own SPDX identifier is open-source "
                             f"({sorted(PERMISSIVE_OR_OSI)})",
           "executed_downloaded_code": False,
           "files": files, "blocked_contract_files": blocked,
           "licence_files": licences, "build_configs_not_stored": configs,
           "generated_by": "scripts/phase2f_acquire_web3bugs_pilot.py"}
    with open(STORE / "PROVENANCE.json", "x") as f:
        json.dump(doc, f, indent=1)
    sums = sorted((r["sha256"], r["path"]) for r in files)
    with open(STORE / "SHA256SUMS", "x") as f:
        f.writelines(f"{h}  {p}\n" for h, p in sums)
    make_read_only(STORE)
    print(f"stored {len(files)} files ({sum(r['kind'] == 'contract_source' for r in files)} .sol); "
          f"blocked {len(blocked)} .sol; configs recorded {len(configs)}")
    for b in blocked:
        print("blocked", b["path"], "-", b["reason"])


if __name__ == "__main__":
    main()
