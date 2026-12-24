"""Phase 2F evidence ledger for the Web3Bugs pilot (reentrancy L1, arithmetic L7).

    env -u PURECHAIN_PRIVATE_KEY python3 -I -B scripts/phase2f_build_evidence_ledger.py

Reads only the frozen raw store (data/external_raw/web3bugs/<commit>/) and
phase2f/pilot_validation/{files,functions}.json. Writes phase2f/evidence_ledger.json
(refuses to overwrite). Nothing downloaded is executed.

Every Web3Bugs L1/L7 finding is one ledger entry. The supporting evidence is the
Code4rena finding itself (a judged High-severity report with sponsor response),
located by its section header in reports/<cid>.md; statuses are parsed from that
section verbatim. Vulnerable sites are curated in BUGS below from the report text
and checked mechanically: every anchor string must occur inside the stored
function's byte span, or the script exits.

The `fit` column (how well the finding matches the v3 label semantics) is
MACHINE-PROPOSED by the assistant that wrote this script and has not been checked
by a human. It is not an annotation and must not be used as one; Phase 2F
annotation calibration (P4) is incomplete (phase2f/annotation_package/).
Static-analyzer output is not used anywhere. Functions without a finding are never
labelled safe: they are "no report finding, not verified negative".
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMMIT = "fd8544e84f0d6cea4b4d6a44ee62d8f7623648f4"
STORE = ROOT / "data" / "external_raw" / "web3bugs" / COMMIT
PV = ROOT / "phase2f" / "pilot_validation"
OUT = ROOT / "phase2f" / "evidence_ledger.json"

# Project family per contest (Web3Bugs contests.csv project); 29 and 35 are both SushiSwap Trident.
FAMILY = {"3": "marginswap", "8": "nftx", "14": "pooltogether", "17": "gro", "23": "notional",
          "29": "sushi-trident", "35": "sushi-trident", "36": "kuiper", "42": "mochi",
          "49": "overlay", "62": "streaming-protocol", "67": "sandclock", "75": "xdefi",
          "89": "hubble", "90": "phuture", "97": "biconomy-hyphen", "104": "joyn",
          "106": "backed", "107": "jpegd", "145": "ens", "192": "tigris", "193": "caviar"}

# Fit classes (machine-proposed). Compatibility with the v3 function-level label
# semantics (SmartBugs/SWC-107 reentrancy; SWC-101 wrapping arithmetic).
FIT = {
    "RE_CLASSIC": ("compatible", "external call / callback before the state update, inside the named function"),
    "RE_CLASSIC_TOKEN_HOOK": ("compatible", "token transfer/mint whose receiver hook (ERC721/ERC777/ERC1155) "
                              "re-enters before the state update; the hook is not visible in-file"),
    "RE_CALLBACK_CROSS_CONTRACT": ("weak", "callback lets the caller manipulate state across contracts; "
                                   "no single ordering defect inside the function"),
    "RE_LIBRARY": ("incompatible", "defect is in an imported library (advisory); the pilot function is only the trigger"),
    "RE_LIBRARY_OR_ORDERING": ("incompatible", "defect is in an inherited library's reentrancy guard/ordering"),
    "AR_WRAP": ("compatible", "silent wraparound: pre-0.8 operator or 0.8 operator inside `unchecked`"),
    "AR_CAST": ("partial", "narrowing/sign cast truncates; not an operator overflow (v3 has no cast-specific label)"),
    "AR_CHECKED_REVERT": ("incompatible", "checked/SafeMath arithmetic reverts (DoS); no wrap occurs"),
    "AR_INVERSE": ("incompatible", "intended wraparound broken by 0.8 checked arithmetic (opposite of SWC-101)"),
    "NO_FIT": ("incompatible", "not an integer overflow/underflow defect"),
}

# (cid, bid, fit, confidence, sites, justification, uncertainty, external_refs)
# site = (path under contracts/, contract, function, role, [anchors])
# role: primary = function the finding names as vulnerable; also_named = finding names it
# as affected by the same defect; context = caller/callee needed to understand it.
BUGS = [
    # ---------------- L1 reentrancy ----------------
    ("3", "H-01", "RE_CLASSIC", "unverifiable", [("3/contracts/MarginRouter.sol", "MarginRouter", "crossSwapExactTokensForTokens", "primary", [])],
     "Report: re-entrancy during cross swap inflates the caller's balance.", "source not stored (licence)", []),
    ("23", "H-02", "RE_LIBRARY_OR_ORDERING", "medium",
     [("23/contracts/external/governance/GovernorAlpha.sol", "GovernorAlpha", "executeProposal", "primary", ["_executeBatch(targets, values, calldatas, proposalId)"]),
      ("23/contracts/external/governance/GovernorAlpha.sol", "GovernorAlpha", "_executeBatch", "context", ["this.executeBatch("])],
     "GovernorAlpha inherits OZ TimelockController whose executeBatch checks readiness after the calls; "
     "a re-entrant schedule lets anyone execute a proposal.",
     "defect lives in the inherited OZ TimelockController (import, not in pilot file)",
     ["https://github.com/OpenZeppelin/openzeppelin-contracts/security/advisories/GHSA-fg47-3c2x-m2wr (cited in report)"]),
    ("29", "H-16", "RE_CALLBACK_CROSS_CONTRACT", "low",
     [("29/trident/contracts/pool/HybridPool.sol", "HybridPool", "flashSwap", "primary", ["_processSwap(token1, recipient, amountOut, context, unwrapBento)", "_updateReserves()"])],
     "Report: flashSwap callback lets the caller exploit pool state to steal funds.",
     "Web3Bugs labels L1, but the mechanism is callback state manipulation, not an ordering bug", []),
    ("36", "H-01", "RE_CLASSIC", "unverifiable", [("36/contracts/contracts/Auction.sol", "Auction", "settleAuction", "primary", [])],
     "Report: re-entrancy in settleAuction allows stealing all funds.", "source not stored (licence)", []),
    ("36", "H-03", "RE_CLASSIC", "unverifiable", [("36/contracts/contracts/Auction.sol", "Auction", "settleAuction", "primary", [])],
     "Report: re-entrancy in settleAuction bypasses the index timelock.", "source not stored (licence); same function as 36/H-01", []),
    ("49", "H-02", "RE_LIBRARY", "medium",
     [("49/contracts/collateral/OverlayV1OVLCollateral.sol", "OverlayV1OVLCollateral", "build", "primary", ['_mint(msg.sender, _positionId, _oiAdjusted, "")']),
      ("49/contracts/collateral/OverlayV1OVLCollateral.sol", "OverlayV1OVLCollateral", "unwind", "also_named", ["_burn(msg.sender, _positionId, _shares)"])],
     "OZ ERC1155Supply updates totalSupply after the receiver hook; build/unwind read stale supply on re-entry.",
     "defect is in OZ ERC1155Supply (library); the code's own comment marks _mint last because of the callback",
     ["https://github.com/OpenZeppelin/openzeppelin-contracts/security/advisories/GHSA-wmpv-c2jp-j2xg (cited in report)"]),
    ("67", "H-02", "RE_CLASSIC", "unverifiable", [("67/sandclock/contracts/Vault.sol", "Vault", "withdraw", "primary", [])],
     "Report: reentrant withdraw returns more value than expected.", "source not stored (licence)", []),
    ("67", "H-04", "RE_CLASSIC", "unverifiable", [("67/sandclock/contracts/Vault.sol", "Vault", "deposit", "primary", [])],
     "Report: deposit() open to reentrancy.", "source not stored (licence)", []),
    ("67", "H-05", "RE_CLASSIC", "unverifiable", [("67/sandclock/contracts/Vault.sol", "Vault", "sponsor", "primary", [])],
     "Report: sponsor() open to reentrancy.", "source not stored (licence)", []),
    ("75", "H-02", "RE_CLASSIC_TOKEN_HOOK", "high",
     [("75/xdefi-distribution/contracts/XDEFIDistribution.sol", "XDEFIDistribution", "_lock", "primary",
       ["_safeMint(destination_", "totalDepositedXDEFI += amount_"]),
      ("75/xdefi-distribution/contracts/XDEFIDistribution.sol", "XDEFIDistribution", "relock", "context", []),
      ("75/xdefi-distribution/contracts/XDEFIDistribution.sol", "XDEFIDistribution", "lock", "context", [])],
     "_safeMint's onERC721Received hook runs before totalDepositedXDEFI is updated, so a re-entrant "
     "updateDistribution counts the deposit as rewards.", "hook is in OZ ERC721 (imported), but the ordering defect is in _lock", []),
    ("89", "H-01", "RE_LIBRARY", "unverifiable", [("89/contracts/legos/Governable.sol", "Governable", "initializer (modifier, OZ)", "primary", [])],
     "Report: OZ initializer modifier allows reentrancy during initialization.", "source not stored (no SPDX); library advisory", []),
    ("104", "H-07", "RE_CLASSIC_TOKEN_HOOK", "high",
     [("104/core-contracts/contracts/CoreCollection.sol", "CoreCollection", "mintToken", "primary",
       ["totalSupply() + amount <= maxSupply", "_handlePayment(mintFee * amount)"]),
      ("104/core-contracts/contracts/ERC721Payable.sol", "ERC721Payable", "_handlePayment", "context",
       ["payableToken.transferFrom(msg.sender, recipient, _amount)"])],
     "payableToken.transferFrom (with a callback token) runs after the supply check and before the mint, "
     "so re-entry mints duplicates.", "requires a payableToken with a transfer hook", []),
    ("106", "H-02", "RE_CLASSIC_TOKEN_HOOK", "medium",
     [("106/contracts/NFTLoanFacilitator.sol", "NFTLoanFacilitator", "lend", "primary",
       ["accumulatedInterest + previousLoanAmount", "loanFacilitatorTransfer(currentLoanOwner, sendLendTicketTo, loanId)"])],
     "On buyout, a transfer to currentLoanOwner (ERC777-style hook) occurs before the lend ticket moves; "
     "the current owner re-enters to change loan terms.",
     "sponsor acknowledged but disagreed with High; same function and mechanism as 106/H-03 (one unit)", []),
    ("106", "H-03", "RE_CLASSIC_TOKEN_HOOK", "medium",
     [("106/contracts/NFTLoanFacilitator.sol", "NFTLoanFacilitator", "lend", "primary",
       ["accumulatedInterest + previousLoanAmount", "loanFacilitatorTransfer(currentLoanOwner, sendLendTicketTo, loanId)"])],
     "Borrower as own lender re-enters lend during the buyout transfer and steals funds.",
     "same function and mechanism as 106/H-02 (one unit)", []),
    ("107", "H-03", "RE_LIBRARY", "low",
     [("107/contracts/vaults/NFTVault.sol", "NFTVault", "initialize", "primary", ["external initializer"])],
     "Report: OZ initializer modifier allows reentrancy during initialization.",
     "library advisory, not cited by ID in the report; sponsor disagreed with High", []),
    ("107", "H-04", "RE_CLASSIC_TOKEN_HOOK", "high",
     [("107/contracts/vaults/yVault/yVault.sol", "YVault", "deposit", "primary",
       ["uint256 balanceBefore = balance()", "token.safeTransferFrom(msg.sender, address(this), _amount)",
        "_mint(msg.sender, shares)"])],
     "balanceBefore is read before safeTransferFrom; an ERC777 tokensToSend hook re-enters deposit and "
     "inflates shares.", "requires an ERC777 vault token", []),
    ("145", "H-01", "RE_CLASSIC_TOKEN_HOOK", "high",
     [("145/contracts/wrapper/NameWrapper.sol", "NameWrapper", "_transferAndBurnFuses", "primary",
       ['_transfer(owner, newOwner, uint256(node), 1, "")', "_setFuses(node, newOwner, fuses, expiry)"]),
      ("145/contracts/wrapper/NameWrapper.sol", "NameWrapper", "setSubnodeOwner", "context", []),
      ("145/contracts/wrapper/NameWrapper.sol", "NameWrapper", "setSubnodeRecord", "context", [])],
     "ERC1155 _transfer invokes onERC1155Received before _setFuses, so the receiver re-enters with stale fuses.",
     "", []),
    ("192", "H-07", "RE_CLASSIC_TOKEN_HOOK", "high",
     [("192/contracts/Position.sol", "Position", "mint", "primary",
       ["_safeMint(_mintTrade.account, newTokenID)", "_tokenIds.increment()"])],
     "_safeMint's onERC721Received hook runs before position arrays and _tokenIds are updated.", "", []),
    ("193", "H-01", "RE_CLASSIC_TOKEN_HOOK", "medium",
     [("193/src/Pair.sol", "Pair", "buy", "primary",
       ["_transferFrom(address(this), msg.sender, outputAmount)",
        "ERC20(baseToken).safeTransferFrom(msg.sender, address(this), inputAmount)"]),
      ("193/src/Pair.sol", "Pair", "sell", "also_named", ["ERC20(baseToken).safeTransfer(msg.sender, outputAmount)"]),
      ("193/src/Pair.sol", "Pair", "add", "also_named", ["ERC20(baseToken).safeTransferFrom(msg.sender, address(this), baseTokenAmount)"]),
      ("193/src/Pair.sol", "Pair", "remove", "also_named", ["ERC20(baseToken).safeTransfer(msg.sender, baseTokenOutputAmount)"])],
     "Fractional balance updates before the base-token transfer; an ERC777 base token re-enters buy at a stale price.",
     "sponsor acknowledged (not confirmed); requires an ERC777 base token", []),
    # ---------------- L7 arithmetic ----------------
    ("8", "H-01", "AR_WRAP", "medium",
     [("8/nftx-protocol-v2/contracts/solidity/token/ERC20FlashMintUpgradeable.sol", "ERC20FlashMintUpgradeable", "flashLoan", "primary",
       ["currentAllowance >= amount + fee", "_burn(address(receiver), amount + fee)"])],
     "Solidity 0.6.8 `amount + fee` wraps, so the allowance check passes and almost nothing is burned.",
     "report notes it is not exploitable while fee is 0", []),
    ("14", "H-02", "AR_CHECKED_REVERT", "high",
     [("14/contracts/yield-source/YearnV2YieldSource.sol", "YearnV2YieldSource", "_withdrawFromVault", "primary",
       ["previousBalance.sub(currentBalance)"])],
     "Operands of SafeMath sub are reversed; every withdrawal reverts.", "logic error, no wraparound", []),
    ("17", "H-01", "AR_WRAP", "low",
     [("17/contracts/pools/oracle/Buoy3Pool.sol", "Buoy3Pool", "safetyCheck", "primary", ["int256(_ratio - lastRatio[i])"]),
      ("17/contracts/insurance/Exposure.sol", "Exposure", "sortVaultsByDelta", "also_named", ["int256("]),
      ("17/contracts/pnl/PnL.sol", "PnL", "decreaseGTokenLastAmount", "also_named", ["int256(-dollarAmount)"])],
     "Pre-0.8 unsigned subtraction/negation wraps before the int256 cast.",
     "judge considered most sites low risk; Buoy3Pool.safetyCheck called a real underflow risk", []),
    ("29", "H-03", "AR_CHECKED_REVERT", "high",
     [("29/trident/contracts/pool/IndexPool.sol", "IndexPool", "_compute", "primary", []),
      ("29/trident/contracts/pool/IndexPool.sol", "IndexPool", "_pow", "context", [])],
     "_pow overflows (0.8 checked) when weightRatio > 10, reverting swaps.", "DoS by revert, not wrap", []),
    ("29", "H-09", "AR_CAST", "high",
     [("29/trident/contracts/pool/IndexPool.sol", "IndexPool", "mint", "primary",
       ["uint120 ratio = uint120(_div(toMint, totalSupply))"])],
     "uint120 cast truncates ratio, so a huge mint pays almost nothing.", "cast truncation, not operator overflow", []),
    ("29", "H-13", "AR_WRAP", "high",
     [("29/trident/contracts/pool/IndexPool.sol", "IndexPool", "mint", "primary", ["amountIn + reserve"])],
     "`amountIn + reserve` inside `unchecked` wraps and passes the balance check.",
     "same function as 29/H-09 (different statement); sponsor acknowledged", []),
    ("35", "H-01", "AR_CAST", "high",
     [("35/trident/contracts/pool/concentrated/ConcentratedLiquidityPool.sol", "ConcentratedLiquidityPool", "burn", "primary",
       ["-int128(amount)"])],
     "uint128 → int128 cast of `amount` changes sign for large values.", "cast, not operator overflow", []),
    ("35", "H-04", "AR_WRAP", "medium",
     [("35/trident/contracts/pool/concentrated/ConcentratedLiquidityPool.sol", "ConcentratedLiquidityPool", "mint", "primary",
       ["amount0Actual + reserve0 <= _balance(token0)", "amount1Actual + reserve1 <= _balance(token1)"])],
     "`amount1Actual + reserve1` inside `unchecked` wraps and passes the balance check.",
     "sponsor disputed; finding kept High in the final report; same family as 29/H-13", []),
    ("35", "H-05", "AR_CAST", "medium",
     [("35/trident/contracts/pool/concentrated/ConcentratedLiquidityPool.sol", "ConcentratedLiquidityPool", "_getAmountsForLiquidity", "primary",
       ["uint128(DyDxMath.getDy("])],
     "uint256 → uint128 casts truncate token amounts owed.", "sponsor first disputed then confirmed", []),
    ("35", "H-09", "AR_CHECKED_REVERT", "medium",
     [("35/trident/contracts/pool/concentrated/ConcentratedLiquidityPool.sol", "ConcentratedLiquidityPool", "rangeFeeGrowth", "primary",
       ["_feeGrowthGlobal0 - lower.feeGrowthOutside0"])],
     "Checked subtraction underflows and reverts.", "same function as 35/H-14", []),
    ("35", "H-14", "AR_INVERSE", "medium",
     [("35/trident/contracts/pool/concentrated/ConcentratedLiquidityPool.sol", "ConcentratedLiquidityPool", "rangeFeeGrowth", "primary",
       ["_feeGrowthGlobal0 - feeGrowthBelow0 - feeGrowthAbove0"])],
     "Uniswap-v3 fee math relies on wraparound; 0.8 checked arithmetic reverts instead (must be unchecked).",
     "opposite of SWC-101", []),
    ("35", "H-15", "NO_FIT", "high",
     [("35/trident/contracts/pool/concentrated/ConcentratedLiquidityPool.sol", "ConcentratedLiquidityPool", "constructor", "primary",
       ["price = _price"])],
     "Missing range check on initial price; later TickMath calls fail.", "Web3Bugs L7 label; not an overflow", []),
    ("42", "H-07", "AR_CHECKED_REVERT", "low",
     [("42/projects/mochi-core/contracts/liquidator/DutchAuctionLiquidator.sol", "DutchAuctionLiquidator", "triggerLiquidation", "primary",
       ["vault.liquidate(_nftId, collateral, debt)"])],
     "Liquidation with non-zero discount underflows in MochiVault.liquidate and reverts.",
     "arithmetic is in MochiVault (not stored, licence); pilot site is the caller", []),
    ("62", "H-09", "AR_CHECKED_REVERT", "unverifiable", [("62/Streaming/src/Locke.sol", "Locke", "(per report)", "primary", [])],
     "Report: large amount*decimals overflows and reverts (DoS).", "source not stored (BUSL-1.1)", []),
    ("90", "H-02", "AR_INVERSE", "medium",
     [("90/contracts/UniswapV2PriceOracle.sol", "UniswapV2PriceOracle", "refreshedAssetPerBaseInUQ", "primary",
       ["address(pair).currentCumulativePrices()", "blockTimestamp - blockTimestampLast",
        "(price0Cumulative - price0CumulativeLast) / timeElapsed"])],
     "Uniswap V2 cumulative-price math expects wraparound; under 0.8 it reverts once accumulators overflow.",
     "the reverting addition is in UniswapV2OracleLibrary (not in the snapshot); the subtraction here also needs unchecked", []),
    ("97", "H-02", "NO_FIT", "low",
     [("97/contracts/hyphen/LiquidityProviders.sol", "LiquidityProviders", "removeLiquidity", "primary",
       ["_amount * getTokenPriceInLPShares(_tokenAddress)"])],
     "Share price manipulation (first-depositor style) makes later liquidity operations overflow and revert.",
     "root cause is price manipulation; overflow is a consequence", []),
    ("192", "H-03", "AR_WRAP", "high",
     [("192/contracts/utils/TradingLibrary.sol", "TradingLibrary", "pnl", "primary",
       ["unchecked {", "_positionSize = _initPositionSize * _currentPrice / _price"])],
     "Attacker-chosen take-profit makes `unchecked` pnl arithmetic overflow, minting ~1e36 tokens.", "", []),
]

HEADER_RE = r"^#+ .*\[\[{bid}\].*$"
NEXT_RE = re.compile(r"^#+ .*\[\[[HM]-\d+\]", re.M)
STATUS_RE = re.compile(r"\[?([\w.' -]+?) \(([^)]+)\) ((?:confirmed|disputed|acknowledged|commented|decreased severity|"
                       r"increased severity|resolved)[^\]*:]*)\]?(?:\((https://[^)]+)\))?")
FIX_RE = re.compile(r"(?i)\b(patched|resolved|fix(?:ed)? (?:has been|was) (?:implemented|merged)|"
                    r"mitigated|fixed in|has been fixed)\b")
FINDING_URL_RE = re.compile(r"\]\((https://github\.com/code-423n4/[^)]+/issues/\d+)\)")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def section(cid: str, bid: str) -> tuple[int, str, str]:
    path = STORE / "reports" / f"{cid}.md"
    txt = path.read_text()
    m = re.search(HEADER_RE.format(bid=re.escape(bid)), txt, re.M)
    if not m:
        sys.exit(f"{cid}/{bid}: section header not found in {path}")
    nxt = NEXT_RE.search(txt, m.end())
    return txt[:m.start()].count("\n") + 1, m.group(0), txt[m.start():nxt.start() if nxt else len(txt)]


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    prov = json.loads((STORE / "PROVENANCE.json").read_text())
    blocked = {b["path"]: b["reason"] for b in prov["blocked_contract_files"]}
    files = {f["path"]: f for f in json.loads((PV / "files.json").read_text())}
    fns = defaultdict(list)
    for r in json.loads((PV / "functions.json").read_text()):
        fns[(r["path"], r["contract"], r["function_name"])].append(r)
    bugs_csv = {(r[0], r[1]): r for r in csv.reader(open(STORE / "results" / "bugs.csv"), skipinitialspace=True)}
    labelled = {k for k, r in bugs_csv.items() if r[2] in ("L1", "L7")}
    curated = {(c, b) for c, b, *_ in BUGS}
    if labelled != curated:
        sys.exit(f"curated table differs from bugs.csv L1/L7: missing {labelled - curated}, extra {curated - labelled}")

    entries = []
    for cid, bid, fit, conf, sites, why, unc, refs in BUGS:
        row = bugs_csv[(cid, bid)]
        line, header, sec = section(cid, bid)
        url = FINDING_URL_RE.search(header)
        statuses = [{"who": w.strip(), "role": "judge" if r.lower() == "judge" else "sponsor", "status": s.strip(),
                     "url": u or None} for w, r, s, u in STATUS_RE.findall(sec)]
        fix = sorted({m.group(0) for m in FIX_RE.finditer(sec)})
        out_sites = []
        for path, contract, fn, role, anchors in sites:
            rel = f"contracts/{path}"
            site = {"path": rel, "contract": contract, "function": fn, "role": role,
                    "source_url": f"https://raw.githubusercontent.com/ZhangZhuoSJTU/Web3Bugs/{COMMIT}/{rel}"}
            if rel in blocked:
                site.update(status="blocked_not_stored", reason=blocked[rel])
                out_sites.append(site)
                continue
            cand = fns.get((rel, contract, fn if fn != "constructor" else "constructor"), [])
            if fn == "constructor":
                cand = [r for r in fns_by_kind(fns, rel, contract, "constructor_definition")]
            if len(cand) != 1:
                sys.exit(f"{cid}/{bid}: {rel} {contract}.{fn}: {len(cand)} matching functions")
            f = cand[0]
            raw = (STORE / rel).read_bytes()
            body = raw[f["start_byte"]:f["end_byte"]]
            if sha256(body) != f["function_text_sha256"]:
                sys.exit(f"{cid}/{bid}: function text hash mismatch for {rel} {fn}")
            anchor_lines = []
            for a in anchors:
                i = body.find(a.encode())
                if i < 0:
                    sys.exit(f"{cid}/{bid}: anchor {a!r} not in {rel} {contract}.{fn}")
                anchor_lines.append({"text": a, "line": raw[:f["start_byte"] + i].count(b"\n") + 1})
            fi = files[rel]
            site.update(status="in_store", function_id=f["function_id"], start_line=f["start_line"],
                        end_line=f["end_line"], anchors=anchor_lines,
                        location=f"{rel}:{f['start_line']}-{f['end_line']}",
                        spdx=fi["spdx"], pragma=fi["pragma"], resolved_solc=fi["resolved_solc"],
                        resolved_solc_status=fi["resolved_solc_status"],
                        resolved_solc_evidence=fi["resolved_solc_evidence"],
                        solidity_arith_semantics=fi["resolved_solc_arith"],
                        v3_arith_semantics_of_operators=f["arith_semantics_of_operators"],
                        exact_input_sha256=f["exact_input_sha256"], model_input_sha256=f["model_input_sha256"],
                        typed_wl_sha256=f["typed_wl_sha256"], function_text_sha256=f["function_text_sha256"],
                        duplicate_cluster=f["duplicate_cluster"], clone_family=f["clone_family"],
                        v3_duplicate=f["v3_duplicate"])
            out_sites.append(site)
        in_store = any(s["status"] == "in_store" and s["role"] == "primary" for s in out_sites)
        entries.append({
            "bug_id": f"web3bugs:{cid}/{bid}", "contest": cid, "web3bugs_label": row[2],
            "category": "reentrancy" if row[2] == "L1" else "arithmetic",
            "title": row[4], "report_anchor": f"{STORE.relative_to(ROOT)}/reports/{cid}.md:{line}",
            "finding_url": url.group(1) if url else None,
            "evidence_type": "audit_finding (Code4rena High severity, judged; Web3Bugs manual label)",
            "statuses": statuses, "documented_fix_mentions": fix, "external_refs": refs,
            "technical_justification": why, "uncertainty": unc,
            "fit_machine_proposed": fit, "fit_v3_compatibility": FIT[fit][0], "fit_meaning": FIT[fit][1],
            "confidence_machine_proposed": conf if in_store else "unverifiable",
            "source_family": f"web3bugs:{FAMILY[cid]}", "template": "none (organic audit-contest code)",
            "primary_site_in_store": in_store, "sites": out_sites})

    doc = {"ledger_version": "1", "store": str(STORE.relative_to(ROOT)), "store_commit": COMMIT,
           "provenance_sha256": sha256((STORE / "PROVENANCE.json").read_bytes()),
           "warning": "fit_machine_proposed and confidence_machine_proposed are machine proposals, NOT "
                      "annotations; P4 (two-annotator calibration) is incomplete. Functions without a finding "
                      "are not verified negatives. No static-analyzer output is used.",
           "entries": entries, "counts": counts(entries),
           "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p.read_bytes())
                             for p in (PV / "files.json", PV / "functions.json", STORE / "results" / "bugs.csv")},
           "generated_by": "scripts/phase2f_build_evidence_ledger.py"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "x") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(doc["counts"], indent=1))


def fns_by_kind(fns, rel, contract, kind):
    return [r for (p, c, _), rs in fns.items() if p == rel and c == contract for r in rs if r["kind"] == kind]


def counts(entries: list[dict]) -> dict:
    out = {}
    for cat in ("reentrancy", "arithmetic"):
        es = [e for e in entries if e["category"] == cat]
        ok = [e for e in es if e["primary_site_in_store"]]
        units = defaultdict(set)  # duplicate_cluster -> bug ids, primary in-store sites
        compat_units, compat_fams = set(), set()
        for e in ok:
            for s in e["sites"]:
                if s["status"] == "in_store" and s["role"] in ("primary", "also_named"):
                    units[s["duplicate_cluster"]].add(e["bug_id"])
                    if e["fit_v3_compatibility"] == "compatible":
                        compat_units.add(s["duplicate_cluster"])
                        compat_fams.add(e["source_family"])
        out[cat] = {"findings": len(es), "findings_primary_site_in_store": len(ok),
                    "findings_blocked": len(es) - len(ok),
                    "function_units_in_store": len(units),
                    "fit_v3_compatibility_of_findings_in_store": dict(Counter(e["fit_v3_compatibility"] for e in ok)),
                    "fit_class_of_findings_in_store": dict(Counter(e["fit_machine_proposed"] for e in ok)),
                    "compatible_function_units": len(compat_units),
                    "compatible_source_families": len(compat_fams),
                    "families_all_findings": len({e["source_family"] for e in es})}
    return out


if __name__ == "__main__":
    main()
