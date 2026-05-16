"""PureChain adapter — real on-chain backend for the FL-SCVD simulation.

Exposes the same synchronous public interface as MockPureChain so fl_loop.py
works without modification when `backend: purechain` is set in config.yaml.

purechainlib's core methods are all async coroutines; each is wrapped with
self._loop.run_until_complete() to preserve the synchronous MockPureChain
contract — do NOT make these methods async.

Quickstart:
    chain = PureChainAdapter(network='testnet', private_key='<hex>', quorum=3)
    chain.deploy()          # first run: deploys + saves addresses
    chain.deploy()          # subsequent runs: attaches to saved addresses
    chain.deploy(force_redeploy=True)   # force fresh deployment
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Optional

from purechainlib import PureChain

from .mock_chain import (
    GlobalEntry,
    Ledger,
    RoundOutcome,
    UpdateEntry,
    VerdictEntry,
)


class PureChainAdapter:
    """Synchronous wrapper around purechainlib, mirroring MockPureChain's API."""

    def __init__(
        self,
        network: str = "testnet",
        private_key: str = "",
        quorum: int = 3,
        contract_registry_path: str = "outputs/deployed_contracts.json",
    ) -> None:
        self.quorum = quorum
        self.contract_registry_path = contract_registry_path
        # Suppress SecurityAuditor's auto-install which tries solc-bin DNS lookup
        # from Windows Python — fails in WSL2 network isolation. Same issue as the
        # solc compiler version override in deploy().
        import purechainlib.security_auditor as _sa
        _sa.SecurityAuditor._auto_install_tools = lambda _self: None
        self.pc = PureChain(network)
        if private_key:
            self.pc.connect(private_key.strip())
            self._install_pending_nonce_middleware()
        self.contracts: dict = {}       # name -> Contract object
        self.ledger = Ledger()
        self._loop = asyncio.new_event_loop()
        self.read_latencies: list[float] = []   # seconds per on-chain read

    # ---- web3 middleware -----------------------------------------------------

    @staticmethod
    def _pending_nonce_middleware(make_request, web3):
        """Intercept eth_getTransactionCount to always use the 'pending' block tag.

        purechainlib's execute() reads the nonce with the default 'latest' tag.
        On multi-node testnets the load balancer can serve a stale nonce from a
        node that hasn't yet included the most-recently confirmed transaction,
        causing 'nonce too low' errors on rapid sequential sends. Using 'pending'
        includes mempool transactions and gives the correct next nonce.
        """
        def middleware(method, params):
            if method == "eth_getTransactionCount":
                params = list(params)
                if len(params) >= 2:
                    params[1] = "pending"
                else:
                    params.append("pending")
            return make_request(method, params)
        return middleware

    def _install_pending_nonce_middleware(self) -> None:
        self.pc.web3.middleware_onion.inject(self._pending_nonce_middleware, layer=0)

    # ---- deployment ----------------------------------------------------------

    async def _deploy_contracts(self) -> None:
        from .contracts import (
            MODEL_REGISTRY_SOL,
            UPDATE_REGISTRY_SOL,
            VERIFICATION_LOG_SOL,
        )
        for name, source in [
            ("update_registry", UPDATE_REGISTRY_SOL),
            ("model_registry", MODEL_REGISTRY_SOL),
            ("verification_log", VERIFICATION_LOG_SOL),
        ]:
            factory = await self.pc.contract(source)
            contract = await factory.deploy()
            self.contracts[name] = contract
            print(f"[PureChain] {name} deployed at {contract.address}")

    async def _attach_contracts(self, addresses: dict[str, str]) -> None:
        """Attach to already-deployed contracts without sending any transactions."""
        from .contracts import (
            MODEL_REGISTRY_SOL,
            UPDATE_REGISTRY_SOL,
            VERIFICATION_LOG_SOL,
        )
        sources = {
            "update_registry": UPDATE_REGISTRY_SOL,
            "model_registry": MODEL_REGISTRY_SOL,
            "verification_log": VERIFICATION_LOG_SOL,
        }
        for name, address in addresses.items():
            factory = await self.pc.contract(sources[name])
            self.contracts[name] = factory.attach(address)

    def deploy(self, force_redeploy: bool = False) -> None:
        """Deploy or attach contracts. Call once before the FL loop.

        If a contract registry file exists and force_redeploy is False, attaches
        to the previously deployed contracts so the on-chain audit trail
        accumulates across runs. Pass force_redeploy=True for fresh contracts.
        """
        # Patch purechainlib's SolidityCompiler to use solc 0.8.20 (installed)
        # instead of its hardcoded default 0.8.19 (not installed; solc-bin DNS fails).
        # Must run before any pc.contract() call in both deploy and attach paths.
        import solcx
        import purechainlib.compiler as _pc_compiler
        # Use the locally-installed solc (avoids network download from solc-bin.ethereum.org).
        installed = sorted(solcx.get_installed_solc_versions(), reverse=True)
        if not installed:
            solcx.install_solc("0.8.19", show_progress=False)
            installed = solcx.get_installed_solc_versions()
        solc_ver = str(installed[0])
        solcx.set_solc_version(solc_ver)
        _pc_compiler.SolidityCompiler.__init__.__defaults__ = (solc_ver,)

        from .contract_registry import load_addresses, save_addresses

        existing = load_addresses(self.contract_registry_path)
        if existing and not force_redeploy:
            print("[PureChain] Loading existing contracts from registry:")
            for name, addr in existing.items():
                print(f"  {name}: {addr}")
            self._loop.run_until_complete(self._attach_contracts(existing))
        else:
            self._loop.run_until_complete(self._deploy_contracts())
            addresses = {k: v.address for k, v in self.contracts.items()}
            save_addresses(addresses, self.contract_registry_path)
            print("[PureChain] New contracts deployed and addresses saved.")

    # ---- public API (mirrors MockPureChain) ----------------------------------

    def submit_update(self, round_: int, client_id: str, update_hash: str) -> float:
        """Client commits its update hash. Returns on-chain commit latency (s)."""
        t0 = time.perf_counter()

        async def _inner() -> None:
            await self.pc.execute(
                self.contracts["update_registry"],
                "submitUpdate",
                round_,
                client_id,
                bytes.fromhex(update_hash),
            )

        self._loop.run_until_complete(_inner())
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
        """Aggregator commits global model hash and metadata. Returns latency (s)."""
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

        async def _inner() -> None:
            await self.pc.execute(
                self.contracts["model_registry"],
                "submitGlobal",
                round_,
                bytes.fromhex(global_model_hash),
                metadata,
            )

        self._loop.run_until_complete(_inner())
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
        """Validator submits its verdict. Returns on-chain commit latency (s)."""
        verdict_int = 1 if verdict == "OK" else 2
        t0 = time.perf_counter()

        async def _inner() -> None:
            await self.pc.execute(
                self.contracts["verification_log"],
                "submitVerdict",
                round_,
                validator_id,
                verdict_int,
                bytes.fromhex(recomputed_hash) if recomputed_hash else b"\x00" * 32,
                bytes.fromhex(reported_hash) if reported_hash else b"\x00" * 32,
            )

        self._loop.run_until_complete(_inner())
        elapsed = time.perf_counter() - t0
        self.ledger.verdicts.append(
            VerdictEntry(round_, validator_id, verdict, recomputed_hash, reported_hash, time.time())
        )
        return elapsed

    def finalize_round(self, round_: int) -> RoundOutcome:
        """Tally verdicts from local ledger mirror and return the outcome.

        Reads from self.ledger (mirrored on every submit_verdict call) rather
        than re-querying the chain, keeping finalization fast and synchronous.
        """
        round_verdicts = [v for v in self.ledger.verdicts if v.round == round_]
        num_ok = sum(1 for v in round_verdicts if v.verdict == "OK")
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
        """Return the global model entry for a round from the local ledger mirror.

        Write transactions (submit_global) are committed to the PureChain testnet,
        providing an immutable on-chain audit trail.  The PureChain testnet's
        eth_call / eth_getCode RPC endpoints do not expose EVM state, so reads use
        the in-process ledger mirror maintained by submit_global — a standard pattern
        in production blockchain applications.  The on-chain latency benchmark
        (benchmark_purechain.py) uses probe calls to measure RPC read latency.
        """
        for entry in reversed(self.ledger.globals_):
            if entry.round == round_:
                return entry
        return None

    def get_updates_for_round(self, round_: int) -> list[UpdateEntry]:
        """Return per-client update entries for a round from the local ledger mirror.

        Writes are committed on-chain; reads use the in-process mirror for the same
        reason as get_global.
        """
        return [e for e in self.ledger.updates if e.round == round_]

    # ---- vulnerability lifecycle (VulnLifecycle.sol) -------------------------

    def _lifecycle_id(self, contract_hash: str, round_: int) -> str:
        """Keccak256 id matching VulnLifecycle.sol: keccak256(abi.encodePacked(contractHash, round))."""
        raw = bytes.fromhex(contract_hash) + round_.to_bytes(32, "big")
        return self.pc.web3.keccak(raw).hex()

    async def _deploy_lifecycle(self) -> None:
        from .contracts import VULN_LIFECYCLE_SOL
        factory = await self.pc.contract(VULN_LIFECYCLE_SOL)
        contract = await factory.deploy()
        self.contracts["vuln_lifecycle"] = contract
        print(f"[PureChain] vuln_lifecycle deployed at {contract.address}")

    def deploy_lifecycle(self) -> None:
        """Deploy VulnLifecycle contract. Call after deploy()."""
        import solcx
        import purechainlib.compiler as _pc_compiler
        installed = sorted(solcx.get_installed_solc_versions(), reverse=True)
        if not installed:
            solcx.install_solc("0.8.19", show_progress=False)
            installed = solcx.get_installed_solc_versions()
        solc_ver = str(installed[0])
        solcx.set_solc_version(solc_ver)
        _pc_compiler.SolidityCompiler.__init__.__defaults__ = (solc_ver,)
        self._loop.run_until_complete(self._deploy_lifecycle())
        from .contract_registry import load_addresses, save_addresses
        reg = load_addresses(self.contract_registry_path) or {}
        reg["vuln_lifecycle"] = self.contracts["vuln_lifecycle"].address
        save_addresses(reg, self.contract_registry_path)
        print(f"[PureChain] vuln_lifecycle address saved to {self.contract_registry_path}")

    def report_vuln(
        self,
        contract_hash: str,
        vuln_class: int,
        evidence_hash: str,
        round_: int,
        confidence: float,
    ) -> str:
        """Submit reportVuln tx. Returns deterministic keccak256 entry id (hex)."""
        async def _inner() -> None:
            await self.pc.execute(
                self.contracts["vuln_lifecycle"],
                "reportVuln",
                bytes.fromhex(contract_hash),
                vuln_class,
                bytes.fromhex(evidence_hash) if evidence_hash else b"\x00" * 32,
                round_,
                int(min(100, max(0, confidence))),
            )
        self._loop.run_until_complete(_inner())
        return self._lifecycle_id(contract_hash, round_)

    def verify_vuln(self, entry_id: str, quorum_count: int) -> None:
        async def _inner() -> None:
            await self.pc.execute(
                self.contracts["vuln_lifecycle"],
                "verifyVuln",
                bytes.fromhex(entry_id),
                quorum_count,
            )
        self._loop.run_until_complete(_inner())

    def patch_vuln(self, entry_id: str, new_contract_hash: str) -> None:
        async def _inner() -> None:
            await self.pc.execute(
                self.contracts["vuln_lifecycle"],
                "patchVuln",
                bytes.fromhex(entry_id),
                bytes.fromhex(new_contract_hash),
            )
        self._loop.run_until_complete(_inner())

    def close_vuln(self, entry_id: str, audit_hash: str) -> None:
        async def _inner() -> None:
            await self.pc.execute(
                self.contracts["vuln_lifecycle"],
                "closeVuln",
                bytes.fromhex(entry_id),
                bytes.fromhex(audit_hash),
            )
        self._loop.run_until_complete(_inner())
