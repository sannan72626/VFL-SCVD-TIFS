"""Local Ethereum adapter — private EVM chain baseline for verifiability overhead.

Backs the same FL-SCVD smart-contract stack (UpdateRegistry, ModelRegistry,
VerificationLog, VulnLifecycle) with a local PyEVM node via web3.py's
EthereumTesterProvider.  Exposes exactly the same synchronous public API as
PureChainAdapter so fl_loop.py switches backends with a single config flag.

This is a *real* EVM: transactions execute EVM bytecode, consume gas, update
a Merkle state trie, and emit events — only the network layer is replaced by
an in-process single-validator node (no P2P propagation, no mempool waiting).

Purpose: isolate how much overhead comes from smart-contract execution vs
how much comes from public-network consensus.  The paper's overhead table
reports:
  • ethereum_local  — EVM execution cost only  (< 5 ms/round)
  • purechain       — EVM + public testnet consensus (≈ 15 s/round)
"""

from __future__ import annotations

import json
import time
from typing import Optional

import solcx
from web3 import Web3, EthereumTesterProvider
from eth_tester import EthereumTester, PyEVMBackend

from .contracts import (
    MODEL_REGISTRY_SOL,
    UPDATE_REGISTRY_SOL,
    VERIFICATION_LOG_SOL,
    VULN_LIFECYCLE_SOL,  # deployed separately via deploy_lifecycle()
)
from .mock_chain import (
    GlobalEntry,
    Ledger,
    RoundOutcome,
    UpdateEntry,
    VerdictEntry,
)


class EthereumAdapter:
    """Local private EVM chain — identical contract logic to PureChainAdapter."""

    def __init__(self, quorum: int = 3) -> None:
        self.quorum = quorum
        self.ledger = Ledger()
        self.contracts: dict = {}   # name -> web3 contract instance

        # Boot a fresh in-process EVM.
        tester = EthereumTester(PyEVMBackend())
        self.w3 = Web3(EthereumTesterProvider(tester))
        self._account = self.w3.eth.accounts[0]

        # Ensure a supported solc is installed.
        installed = solcx.get_installed_solc_versions()
        if not installed:
            solcx.install_solc("0.8.19", show_progress=False)
            installed = solcx.get_installed_solc_versions()
        solcx.set_solc_version(str(sorted(installed, reverse=True)[0]))

    # ---- deploy -------------------------------------------------------------

    def deploy(self, force_redeploy: bool = False) -> None:
        """Compile and deploy contracts to the local EVM.  Always deploys fresh."""
        for name, source in [
            ("update_registry",  UPDATE_REGISTRY_SOL),
            ("model_registry",   MODEL_REGISTRY_SOL),
            ("verification_log", VERIFICATION_LOG_SOL),
        ]:
            compiled = solcx.compile_source(
                source,
                output_values=["abi", "bin"],
                evm_version="berlin",
            )
            contract_id = list(compiled.keys())[0]
            abi      = compiled[contract_id]["abi"]
            bytecode = compiled[contract_id]["bin"]

            factory  = self.w3.eth.contract(abi=abi, bytecode=bytecode)
            tx_hash  = factory.constructor().transact({"from": self._account})
            receipt  = self.w3.eth.get_transaction_receipt(tx_hash)
            self.contracts[name] = self.w3.eth.contract(
                address=receipt["contractAddress"], abi=abi
            )

    # ---- public API (mirrors PureChainAdapter / MockPureChain) --------------

    def submit_update(self, round_: int, client_id: str, update_hash: str) -> float:
        t0 = time.perf_counter()
        self.contracts["update_registry"].functions.submitUpdate(
            round_, client_id, bytes.fromhex(update_hash)
        ).transact({"from": self._account})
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
        self.contracts["model_registry"].functions.submitGlobal(
            round_, bytes.fromhex(global_model_hash), metadata
        ).transact({"from": self._account})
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
        self.contracts["verification_log"].functions.submitVerdict(
            round_,
            validator_id,
            verdict_int,
            bytes.fromhex(recomputed_hash) if recomputed_hash else b"\x00" * 32,
            bytes.fromhex(reported_hash) if reported_hash else b"\x00" * 32,
        ).transact({"from": self._account})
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

    def deploy_lifecycle(self) -> None:
        """Deploy VulnLifecycle contract.  Must be called before report_vuln/verify_vuln."""
        compiled = solcx.compile_source(
            VULN_LIFECYCLE_SOL,
            output_values=["abi", "bin"],
            evm_version="berlin",
            optimize=True,
            optimize_runs=200,
        )
        contract_id = list(compiled.keys())[0]
        abi      = compiled[contract_id]["abi"]
        bytecode = compiled[contract_id]["bin"]
        factory  = self.w3.eth.contract(abi=abi, bytecode=bytecode)
        tx_hash  = factory.constructor().transact({"from": self._account})
        receipt  = self.w3.eth.get_transaction_receipt(tx_hash)
        self.contracts["vuln_lifecycle"] = self.w3.eth.contract(
            address=receipt["contractAddress"], abi=abi
        )

    # ---- lifecycle (VulnLifecycle) ------------------------------------------

    def report_vuln(
        self,
        contract_hash: str,
        vuln_class: int,
        evidence_hash: str,
        round_: int,
        confidence: float,
    ) -> str:
        entry_id = self.w3.keccak(
            bytes.fromhex(contract_hash) + round_.to_bytes(32, "big")
        ).hex()
        self.contracts["vuln_lifecycle"].functions.reportVuln(
            bytes.fromhex(contract_hash),
            vuln_class,
            bytes.fromhex(evidence_hash) if evidence_hash else b"\x00" * 32,
            round_,
            int(min(100, max(0, confidence))),
        ).transact({"from": self._account})
        return entry_id

    def verify_vuln(self, entry_id: str, quorum_count: int) -> None:
        self.contracts["vuln_lifecycle"].functions.verifyVuln(
            bytes.fromhex(entry_id), quorum_count
        ).transact({"from": self._account})

    def read_latency(self) -> float:
        """Return a representative on-chain read latency (seconds)."""
        t0 = time.perf_counter()
        _ = self.w3.eth.block_number
        return time.perf_counter() - t0
