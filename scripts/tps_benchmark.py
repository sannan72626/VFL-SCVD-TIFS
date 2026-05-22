"""TPS benchmark — burst vs sequential for PureChain and Sepolia.

Sends N submitUpdate transactions against a pre-deployed UpdateRegistry:
  • burst mode   : all N sent without waiting, then wait for all receipts
  • sequential   : wait for each receipt before sending the next

Run:
    PURECHAIN_PRIVATE_KEY=<hex> python scripts/tps_benchmark.py --chain purechain
    PURECHAIN_PRIVATE_KEY=<hex> python scripts/tps_benchmark.py --chain sepolia
    PURECHAIN_PRIVATE_KEY=<hex> python scripts/tps_benchmark.py --chain both
"""

import argparse
import os
import statistics
import sys
import time

import solcx
from eth_account import Account
from web3 import Web3

try:
    from web3.middleware import ExtraDataToPOAMiddleware as _POAMiddleware
except ImportError:
    from web3.middleware import geth_poa_middleware as _POAMiddleware

# ── pre-deployed contract addresses ─────────────────────────────────────────
CONTRACTS = {
    "purechain": {
        "rpc":              "https://purechainnode.com:8547",
        "update_registry":  "0x17e22A5baDBaCf3CeCC6f7D31b692F67FFe98236",
        "tx_type":          "legacy",   # gasPrice=0
        "chain_id":         900520900520,
    },
    "sepolia": {
        "rpc":              "https://sepolia.gateway.tenderly.co",
        "update_registry":  "0x2Fe26f9bfFDAFa4B50BAfBe5bA4c1440a741cc36",
        "tx_type":          "eip1559",
        "chain_id":         11155111,
    },
}

UPDATE_REGISTRY_SOL = """
// SPDX-License-Identifier: MIT
pragma solidity >=0.8.19;
contract UpdateRegistry {
    mapping(uint256 => mapping(string => bytes32)) public updates;
    event UpdateSubmitted(uint256 indexed round, string clientId, bytes32 updateHash);
    function submitUpdate(uint256 round_, string calldata clientId, bytes32 updateHash) external {
        updates[round_][clientId] = updateHash;
        emit UpdateSubmitted(round_, clientId, updateHash);
    }
}
"""


def _compile_abi():
    installed = solcx.get_installed_solc_versions()
    if not installed:
        solcx.install_solc("0.8.19", show_progress=False)
        installed = solcx.get_installed_solc_versions()
    solcx.set_solc_version(str(sorted(installed, reverse=True)[0]))
    compiled = solcx.compile_source(
        UPDATE_REGISTRY_SOL, output_values=["abi"], evm_version="berlin"
    )
    return compiled[list(compiled.keys())[0]]["abi"]


def _connect(chain: str) -> tuple[Web3, object, dict]:
    cfg = CONTRACTS[chain]
    w3 = Web3(Web3.HTTPProvider(cfg["rpc"], request_kwargs={"timeout": 30}))
    w3.middleware_onion.inject(_POAMiddleware, layer=0)
    assert w3.is_connected(), f"Cannot connect to {chain}"
    print(f"[{chain}] Connected  chainId={w3.eth.chain_id}")

    pk = os.environ.get("PURECHAIN_PRIVATE_KEY", "")
    assert pk, "Set PURECHAIN_PRIVATE_KEY env var"
    account = Account.from_key(pk.strip())
    bal = w3.from_wei(w3.eth.get_balance(account.address), "ether")
    print(f"[{chain}] Wallet {account.address}  balance={bal:.4f}")

    abi = _compile_abi()
    contract = w3.eth.contract(address=cfg["update_registry"], abi=abi)
    return w3, account, contract, cfg


def _build_tx(w3, account, contract, cfg, nonce, idx):
    fn = contract.functions.submitUpdate(
        9999,
        f"bench_{idx:03d}",
        bytes.fromhex(f"{idx:064x}"[:64]),
    )
    base = {
        "from":  account.address,
        "nonce": nonce,
        "gas":   80_000,
    }
    if cfg["tx_type"] == "legacy":
        base["gasPrice"] = 0
    else:
        latest   = w3.eth.get_block("latest")
        base_fee = latest.get("baseFeePerGas", w3.eth.gas_price)
        priority = w3.to_wei(2, "gwei")
        base["maxFeePerGas"]         = int(base_fee * 1.5) + priority
        base["maxPriorityFeePerGas"] = priority
        base["type"]                 = 2
    return fn.build_transaction(base)


def run_burst(chain: str, n: int = 20) -> dict:
    w3, account, contract, cfg = _connect(chain)
    print(f"\n[{chain}] === BURST benchmark  n={n} ===")

    start_nonce = w3.eth.get_transaction_count(account.address, "pending")
    tx_hashes   = []

    t_start = time.perf_counter()
    for i in range(n):
        tx     = _build_tx(w3, account, contract, cfg, start_nonce + i, i)
        signed = account.sign_transaction(tx)
        h      = w3.eth.send_raw_transaction(signed.raw_transaction)
        tx_hashes.append(h)
        if i == 0:
            t_first_send = time.perf_counter()

    t_all_sent = time.perf_counter()
    print(f"[{chain}]   {n} txs sent in {t_all_sent - t_start:.2f}s  (waiting for receipts…)")

    receipt_times = []
    for h in tx_hashes:
        w3.eth.wait_for_transaction_receipt(h, timeout=300)
        receipt_times.append(time.perf_counter())

    t_last = receipt_times[-1]
    elapsed = t_last - t_first_send
    tps     = n / elapsed

    block_nums = [
        w3.eth.get_transaction_receipt(h)["blockNumber"] for h in tx_hashes
    ]
    blocks_used = len(set(block_nums))
    print(f"[{chain}]   elapsed={elapsed:.2f}s  TPS={tps:.2f}  blocks_used={blocks_used}")
    return {"chain": chain, "mode": "burst", "n": n, "elapsed_s": round(elapsed, 2),
            "tps": round(tps, 2), "blocks_used": blocks_used}


def run_sequential(chain: str, n: int = 10) -> dict:
    w3, account, contract, cfg = _connect(chain)
    print(f"\n[{chain}] === SEQUENTIAL benchmark  n={n} ===")

    times = []
    for i in range(n):
        nonce  = w3.eth.get_transaction_count(account.address, "pending")
        tx     = _build_tx(w3, account, contract, cfg, nonce, 100 + i)
        signed = account.sign_transaction(tx)
        t0     = time.perf_counter()
        h      = w3.eth.send_raw_transaction(signed.raw_transaction)
        w3.eth.wait_for_transaction_receipt(h, timeout=300)
        times.append(time.perf_counter() - t0)
        print(f"[{chain}]   tx {i+1:2d}/{n}  {times[-1]:.2f}s")

    total = sum(times)
    tps   = n / total
    print(f"[{chain}]   total={total:.2f}s  mean/tx={statistics.mean(times):.2f}s  TPS={tps:.2f}")
    return {"chain": chain, "mode": "sequential", "n": n, "elapsed_s": round(total, 2),
            "tps": round(tps, 2), "mean_tx_s": round(statistics.mean(times), 2)}


def print_table(results: list[dict]):
    print("\n" + "=" * 65)
    print(f"  {'Chain':<12} {'Mode':<12} {'N':>4} {'Elapsed(s)':>12} {'TPS':>8}")
    print("=" * 65)
    for r in results:
        extra = f"  (blocks={r['blocks_used']})" if "blocks_used" in r else \
                f"  (mean/tx={r.get('mean_tx_s','?')}s)"
        print(f"  {r['chain']:<12} {r['mode']:<12} {r['n']:>4} {r['elapsed_s']:>12.2f} {r['tps']:>8.2f}{extra}")
    print("=" * 65)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", choices=["purechain", "sepolia", "both"], default="purechain")
    ap.add_argument("--n-burst",      type=int, default=30)
    ap.add_argument("--n-sequential", type=int, default=10)
    args = ap.parse_args()

    chains = ["purechain", "sepolia"] if args.chain == "both" else [args.chain]
    results = []
    for c in chains:
        results.append(run_burst(c, args.n_burst))
        results.append(run_sequential(c, args.n_sequential))

    print_table(results)

    import json, pathlib
    out = pathlib.Path("outputs/tps_benchmark_results.json")
    out.parent.mkdir(exist_ok=True)
    json.dump(results, out.open("w"), indent=2)
    print(f"\nResults saved to {out}")
