"""Sepolia adapter — Ethereum public testnet baseline for verifiability overhead.

Backs the same FL-SCVD smart-contract stack on Ethereum Sepolia, giving a
reviewer-trusted comparison against PureChain.  Uses the same Solidity contracts
as PureChain and EthereumAdapter; only the network layer differs.

Purpose in the paper:
  • ethereum_local  — EVM execution cost, no network (362 ms/round)
  • sepolia         — Ethereum public testnet, PoS consensus  (TBD ms/round)
  • purechain       — PureChain public testnet               (15,395 ms/round)

Usage:
    adapter = SepoliaAdapter(
        private_key=os.environ['PURECHAIN_PRIVATE_KEY'],
        quorum=3,
        rpc_url='https://ethereum-sepolia-rpc.publicnode.com',   # or Infura/Alchemy
    )
    adapter.deploy()   # compiles + deploys 3 contracts to Sepolia
    # ... FL loop runs as normal ...

Required env / args:
    private_key  — hex private key; wallet must hold Sepolia ETH for gas.
    rpc_url      — Sepolia JSON-RPC endpoint.  Public endpoints work but an
                   Infura/Alchemy key is recommended for 100+ transactions.
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional

import solcx
from web3 import Web3
try:
    from web3.middleware import ExtraDataToPOAMiddleware as _POAMiddleware
except ImportError:
    from web3.middleware import geth_poa_middleware as _POAMiddleware  # web3 < 7
from eth_account import Account

from .contracts import (
    MODEL_REGISTRY_SOL,
    UPDATE_REGISTRY_SOL,
    VERIFICATION_LOG_SOL,
    VULN_LIFECYCLE_SOL,
)
from .mock_chain import (
    GlobalEntry,
    Ledger,
    RoundOutcome,
    UpdateEntry,
    VerdictEntry,
)

# Public Sepolia endpoints (tried in order; first reachable wins).
_PUBLIC_RPCS = [
    "https://sepolia.gateway.tenderly.co",
    "https://rpc.ankr.com/eth_sepolia",
    "https://ethereum-sepolia-rpc.publicnode.com",
    "https://sepolia.drpc.org",
]


def _connect(rpc_url: str | None) -> Web3:
    candidates = [rpc_url] if rpc_url else _PUBLIC_RPCS
    for url in candidates:
        if not url:
            continue
        try:
            w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 15}))
            w3.middleware_onion.inject(_POAMiddleware, layer=0)
            if w3.is_connected():
                print(f"[Sepolia] Connected to {url}  chainId={w3.eth.chain_id}")
                return w3
        except Exception:
            pass
    raise ConnectionError(
        "Could not connect to any Sepolia RPC. "
        "Set SEPOLIA_RPC_URL or pass rpc_url= explicitly."
    )


class SepoliaAdapter:
    """Ethereum Sepolia public testnet — same contracts as PureChain."""

    def __init__(
        self,
        private_key: str = "",
        quorum: int = 3,
        rpc_url: str | None = None,
    ) -> None:
        self.quorum = quorum
        self.ledger = Ledger()
        self.contracts: dict = {}

        rpc_url = rpc_url or os.environ.get("SEPOLIA_RPC_URL")
        self.w3 = _connect(rpc_url)

        if not private_key:
            private_key = os.environ.get("PURECHAIN_PRIVATE_KEY", "")
        if not private_key:
            raise ValueError("private_key required (or set PURECHAIN_PRIVATE_KEY env var)")

        self._account = Account.from_key(private_key.strip())
        bal = self.w3.eth.get_balance(self._account.address)
        bal_eth = self.w3.from_wei(bal, "ether")
        print(f"[Sepolia] Wallet {self._account.address}  balance={bal_eth:.4f} ETH")
        if bal == 0:
            raise ValueError(
                f"Wallet {self._account.address} has 0 Sepolia ETH. "
                "Fund it at https://sepoliafaucet.com before deploying."
            )

        installed = solcx.get_installed_solc_versions()
        if not installed:
            solcx.install_solc("0.8.19", show_progress=False)
            installed = solcx.get_installed_solc_versions()
        solcx.set_solc_version(str(sorted(installed, reverse=True)[0]))

    # ---- helpers ------------------------------------------------------------

    def _send(self, fn, gas_estimate_multiplier: float = 1.4) -> None:
        """Build, sign and send an EIP-1559 transaction; wait for receipt.

        Uses maxPriorityFeePerGas=2 gwei on top of baseFee×1.5 to ensure the tx
        lands quickly on Sepolia even under moderate congestion.  Retries once
        with 2× fees if the first attempt times out.
        """
        for attempt in range(2):
            nonce = self.w3.eth.get_transaction_count(
                self._account.address, block_identifier="pending"
            )
            try:
                gas = int(fn.estimate_gas({"from": self._account.address}) * gas_estimate_multiplier)
            except Exception:
                gas = 300_000

            latest   = self.w3.eth.get_block("latest")
            base_fee = latest.get("baseFeePerGas", self.w3.eth.gas_price)
            # Priority fee: 2 gwei (first attempt), 4 gwei (retry)
            priority = self.w3.to_wei(2 * (attempt + 1), "gwei")
            max_fee  = int(base_fee * 1.5 * (attempt + 1)) + priority

            tx = fn.build_transaction({
                "from":                 self._account.address,
                "nonce":                nonce,
                "gas":                  gas,
                "maxFeePerGas":         max_fee,
                "maxPriorityFeePerGas": priority,
                "type":                 2,
            })
            signed   = self._account.sign_transaction(tx)
            tx_hash  = self.w3.eth.send_raw_transaction(signed.raw_transaction)
            try:
                self.w3.eth.wait_for_transaction_receipt(tx_hash, timeout=300)
                return
            except Exception:
                if attempt == 0:
                    print(f"[Sepolia] tx timeout, retrying with higher fees …")
                else:
                    raise

    def _deploy_contract(self, source: str) -> object:
        """Compile source, deploy to Sepolia, return contract instance."""
        compiled = solcx.compile_source(
            source,
            output_values=["abi", "bin"],
            evm_version="berlin",
        )
        contract_id = list(compiled.keys())[0]
        abi      = compiled[contract_id]["abi"]
        bytecode = compiled[contract_id]["bin"]

        nonce    = self.w3.eth.get_transaction_count(
            self._account.address, block_identifier="pending"
        )
        latest   = self.w3.eth.get_block("latest")
        base_fee = latest.get("baseFeePerGas", self.w3.eth.gas_price)
        priority = self.w3.to_wei(2, "gwei")
        max_fee  = int(base_fee * 1.5) + priority

        factory = self.w3.eth.contract(abi=abi, bytecode=bytecode)
        try:
            gas = int(factory.constructor().estimate_gas({"from": self._account.address}) * 1.4)
        except Exception:
            gas = 3_000_000
        tx = factory.constructor().build_transaction({
            "from":                 self._account.address,
            "nonce":                nonce,
            "gas":                  gas,
            "maxFeePerGas":         max_fee,
            "maxPriorityFeePerGas": priority,
            "type":                 2,
        })
        signed  = self._account.sign_transaction(tx)
        tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash, timeout=300)
        return self.w3.eth.contract(address=receipt["contractAddress"], abi=abi)

    # ---- deploy -------------------------------------------------------------

    def deploy(self, force_redeploy: bool = False) -> None:
        """Compile and deploy contracts to Sepolia."""
        for name, source in [
            ("update_registry",  UPDATE_REGISTRY_SOL),
            ("model_registry",   MODEL_REGISTRY_SOL),
            ("verification_log", VERIFICATION_LOG_SOL),
        ]:
            print(f"[Sepolia] Deploying {name} ...")
            self.contracts[name] = self._deploy_contract(source)
            print(f"[Sepolia] {name} → {self.contracts[name].address}")

    # ---- public API (mirrors PureChainAdapter / EthereumAdapter) ------------

    def submit_update(self, round_: int, client_id: str, update_hash: str) -> float:
        t0 = time.perf_counter()
        self._send(
            self.contracts["update_registry"].functions.submitUpdate(
                round_, client_id, bytes.fromhex(update_hash)
            )
        )
        elapsed = time.perf_counter() - t0
        self.ledger.updates.append(
            UpdateEntry(round_, client_id, update_hash, time.time())
        )
        return elapsed

    def submit_global(
        self,
        round_: int,
        global_model_hash: str,
        aggregation_rule: str,
        weights: dict,
        client_update_hashes: dict,
        evidence_hash: str = "",
    ) -> float:
        metadata = json.dumps(
            {
                "aggregation_rule": aggregation_rule,
                "weights": weights,
                "client_update_hashes": client_update_hashes,
                "evidence_hash": evidence_hash,
            },
            sort_keys=True,
        )
        t0 = time.perf_counter()
        self._send(
            self.contracts["model_registry"].functions.submitGlobal(
                round_, bytes.fromhex(global_model_hash), metadata
            )
        )
        elapsed = time.perf_counter() - t0
        self.ledger.globals_.append(
            GlobalEntry(
                round_,
                global_model_hash,
                aggregation_rule,
                weights,
                client_update_hashes,
                time.time(),
                evidence_hash,
            )
        )
        return elapsed

    def submit_verdict(
        self,
        round_: int,
        validator_id: str,
        verdict: str,
        recomputed_hash: str,
        reported_hash: str,
    ) -> float:
        verdict_int = 1 if verdict == "OK" else 2
        t0 = time.perf_counter()
        self._send(
            self.contracts["verification_log"].functions.submitVerdict(
                round_,
                validator_id,
                verdict_int,
                bytes.fromhex(recomputed_hash) if recomputed_hash else b"\x00" * 32,
                bytes.fromhex(reported_hash) if reported_hash else b"\x00" * 32,
            )
        )
        elapsed = time.perf_counter() - t0
        self.ledger.verdicts.append(
            VerdictEntry(round_, validator_id, verdict, recomputed_hash, reported_hash, time.time())
        )
        return elapsed

    def finalize_round(self, round_: int) -> RoundOutcome:
        round_verdicts = [v for v in self.ledger.verdicts if v.round == round_]
        num_ok     = sum(1 for v in round_verdicts if v.verdict == "OK")
        num_reject = sum(1 for v in round_verdicts if v.verdict == "REJECT")

        finalized = num_ok >= self.quorum
        accepted_hash: Optional[str] = None
        if finalized:
            ok_hashes = {v.recomputed_hash for v in round_verdicts if v.verdict == "OK"}
            if len(ok_hashes) == 1:
                accepted_hash = ok_hashes.pop()
            else:
                finalized = False

        outcome = RoundOutcome(
            round=round_,
            finalized=finalized,
            accepted_global_hash=accepted_hash,
            num_ok=num_ok,
            num_reject=num_reject,
            timestamp=time.time(),
        )
        self.ledger.outcomes.append(outcome)
        return outcome

    def get_global(self, round_: int) -> GlobalEntry | None:
        for entry in reversed(self.ledger.globals_):
            if entry.round == round_:
                return entry
        return None

    def get_updates_for_round(self, round_: int) -> list[UpdateEntry]:
        return [e for e in self.ledger.updates if e.round == round_]

    def read_latency(self) -> float:
        t0 = time.perf_counter()
        _ = self.w3.eth.block_number
        return time.perf_counter() - t0
