"""Shared code for E8 (iotj_experiments/PROTOCOL_E8.md): live end-to-end PureChain.

* compile/deploy/read the FLAuditRegistry contract
  (iotj_experiments/purechain/contracts/FLAuditRegistry.sol);
* Sender: one account, locally signed transactions, sequential nonces, receipt timing;
* LiveChain: the ledger object handed to the unmodified src.fl_loop (MockPureChain API).
  Clients and the aggregator send from their own registered accounts; finalize_round
  reads the round's status and accepted digest from the contract;
* validator processes (``--serve``): each generates its own account in memory, reads the
  round from the contract, replays it with the unmodified src.validator.Validator against
  the off-chain artifact store, and sends its own verdict transaction. They also
  reproduce prediction records to confirm findings and closures;
* compute_record: the per-function prediction record (same fields as E6).

No key is ever printed, logged or written. The owner key is read from
PURECHAIN_PRIVATE_KEY by the calling script only; role keys exist only in memory.
No file under src/ is modified.

Runs with the repository .venv. web3/eth_account/solcx are taken from the user
site-packages, appended *after* the venv's own paths (see DEVIATIONS.md D8a).
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
USER_SITE = os.path.expanduser("~/.local/lib/python3.12/site-packages")
RPC = "https://purechainnode.com:8547"
SOLC = "0.8.20"
CONTRACT_PATH = os.path.join(REPO, "iotj_experiments/purechain/contracts/FLAuditRegistry.sol")
STATUS = {0: "NONE", 1: "POSTED", 2: "FINALIZED", 3: "REJECTED"}
FSTATE = {0: "NONE", 1: "REPORTED", 2: "VERIFIED", 3: "PATCHED", 4: "CLOSED"}
PROBE_GAS = 400_000


def enable_web3() -> None:
    if ".venv" in sys.prefix:
        import torch  # noqa: F401  (venv torch/numpy must be imported before the user site is visible)
    if USER_SITE not in sys.path:
        sys.path.append(USER_SITE)


def canonical(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":")).encode()


def b32(h: str) -> bytes:
    h = (h or "").removeprefix("0x")
    return bytes.fromhex(h) if h else b"\x00" * 32


def hx(b) -> str:
    return bytes(b).hex()


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


# ------------------------------------------------------------------ chain access
def compile_registry():
    enable_web3()
    import solcx
    with open(CONTRACT_PATH) as f:
        src = f.read()
    out = solcx.compile_source(src, output_values=["abi", "bin"], solc_version=SOLC,
                               optimize=True, optimize_runs=200, evm_version="berlin")
    (_, c), = out.items()
    return c["abi"], c["bin"], hashlib.sha256(src.encode()).hexdigest()


def connect(rpc: str = RPC):
    enable_web3()
    from web3 import Web3
    from web3.middleware import geth_poa_middleware
    w3 = Web3(Web3.HTTPProvider(rpc, request_kwargs={"timeout": 30}))
    w3.middleware_onion.inject(geth_poa_middleware, layer=0)
    return w3


def new_account():
    enable_web3()
    from eth_account import Account
    return Account.create()


# The public RPC endpoint is load-balanced over nodes that can lag one another by a block
# or more (DEVIATIONS.md D8). Every read and gas estimate is therefore pinned to the
# highest block in which this process has seen one of its transactions (or that the
# coordinator passed on), and retried while the serving node has not imported it.
_LAST_BLOCK = [0]


def seen(block) -> None:
    _LAST_BLOCK[0] = max(_LAST_BLOCK[0], int(block or 0))


def last_block() -> int:
    return _LAST_BLOCK[0]


def pinned(f, tries: int = 80):
    """f(block_identifier) evaluated at the pinned block; retried on node lag."""
    from web3.exceptions import ContractLogicError
    logic_errors = 0
    for i in range(tries):
        b = _LAST_BLOCK[0] or "latest"
        try:
            return f(b)
        except ContractLogicError:
            logic_errors += 1
            if logic_errors > 3:
                raise
        except Exception:  # noqa: BLE001  (header not found / block not found on a lagging node)
            if i == tries - 1:
                raise
        time.sleep(0.25)


class Sender:
    """One account. Sequential, locally signed, legacy (gasPrice) transactions."""
    # PureChain is gas-free; its load-balanced eth_gasPrice alternates 0/10 (D8), so 0 is fixed.
    GAS_PRICE: int | None = 0

    def __init__(self, w3, account, role: str, log: list | None = None):
        self.w3, self.acct, self.role = w3, account, role
        self.address = account.address
        self.log = log if log is not None else []
        self.chain_id = w3.eth.chain_id
        self.nonce = max(w3.eth.get_transaction_count(self.address, "pending") for _ in range(6))

    def _raw(self, tx) -> bytes:
        s = self.acct.sign_transaction(tx)
        return getattr(s, "raw_transaction", None) or s.rawTransaction

    def send(self, fn, label: str, gas: int | None = None, meta: dict | None = None) -> dict:
        """fn: a bound contract function or constructor. gas=None estimates (and raises
        if the call would revert); a fixed gas sends without estimation (probes)."""
        from web3 import Web3
        params = {"from": self.address, "nonce": self.nonce, "chainId": self.chain_id,
                  "gasPrice": self.GAS_PRICE if self.GAS_PRICE is not None else self.w3.eth.gas_price}
        estimated = gas is None
        if estimated:
            gas = int(pinned(lambda b: fn.estimate_gas({"from": self.address}, block_identifier=b))
                      * 1.25) + 20_000
        params["gas"] = gas
        raw = self._raw(fn.build_transaction(params))
        h = Web3.keccak(raw)
        t0 = time.perf_counter()
        for attempt in range(4):
            try:
                self.w3.eth.send_raw_transaction(raw)
                break
            except Exception as e:  # noqa: BLE001
                msg = str(e).lower()
                if "already known" in msg or "known transaction" in msg:
                    break
                if attempt == 3:
                    raise
                time.sleep(1.0)
        self.nonce += 1
        rcpt = self.w3.eth.wait_for_transaction_receipt(h, timeout=240, poll_latency=0.1)
        lat = time.perf_counter() - t0
        seen(rcpt["blockNumber"])
        row = {"role": self.role, "from": self.address, "label": label, "tx_hash": hx(h),
               "status": int(rcpt["status"]), "gas_used": int(rcpt["gasUsed"]), "gas_limit": gas,
               "gas_estimated": estimated, "block": int(rcpt["blockNumber"]),
               "latency_sec": lat, "effective_gas_price": int(rcpt.get("effectiveGasPrice", 0) or 0),
               **(meta or {})}
        if rcpt.get("contractAddress"):
            row["contract_address"] = rcpt["contractAddress"]
        if row["status"] == 0:
            row["revert_reason"] = self.revert_reason(fn, int(rcpt["blockNumber"]) - 1)
        self.log.append(row)
        return row

    def revert_reason(self, fn, block) -> str:
        try:
            fn.call({"from": self.address}, block_identifier=block)
            return "(call at parent block succeeds)"
        except Exception as e:  # noqa: BLE001
            return str(e)[:200]


class Registry:
    def __init__(self, w3, address: str, abi):
        self.w3, self.address = w3, address
        self.c = w3.eth.contract(address=address, abi=abi)

    def round(self, r: int) -> dict:
        st, nu, ok, rej, posted, acc, meta = pinned(lambda b: self.c.functions.getRound(r).call(block_identifier=b))
        return {"status": STATUS[st], "n_updates": nu, "n_ok": ok, "n_reject": rej,
                "posted": hx(posted), "accepted": hx(acc), "metadata": meta}

    def updates(self, r: int) -> list[dict]:
        accts, ids, hs = pinned(lambda b: self.c.functions.getUpdates(r).call(block_identifier=b))
        return [{"account": a, "client_id": i, "hash": hx(h)} for a, i, h in zip(accts, ids, hs)]

    def verdicts(self, r: int) -> list[dict]:
        return [{"validator": v[0], "verdict": {1: "OK", 2: "REJECT"}[v[1]], "recomputed": hx(v[2]),
                 "reported": hx(v[3]), "counted": bool(v[4])}
                for v in pinned(lambda b: self.c.functions.getVerdicts(r).call(block_identifier=b))]

    def finding(self, fid: bytes) -> dict:
        f = pinned(lambda b: self.c.functions.getFinding(fid).call(block_identifier=b))
        keys = ["source_hash", "function_key", "round", "model_digest", "record_digest", "vuln_class",
                "confidence", "state", "confirmations", "closures", "patched_source_hash",
                "reassess_digest", "reassess_class"]
        d = dict(zip(keys, f))
        for k in ("source_hash", "function_key", "model_digest", "record_digest",
                  "patched_source_hash", "reassess_digest"):
            d[k] = hx(d[k])
        d["state"] = FSTATE[d["state"]]
        return d

    def finding_ids(self) -> list[bytes]:
        n = pinned(lambda b: self.c.functions.findingCount().call(block_identifier=b))
        return [pinned(lambda b: self.c.functions.findingIds(i).call(block_identifier=b)) for i in range(n)]

    def roles(self) -> dict:
        o, a, g, cs, vs, q, s = pinned(lambda b: self.c.functions.getRoles().call(block_identifier=b))
        return {"owner": o, "aggregator": a, "gateway": g, "clients": list(cs),
                "client_ids": {c: pinned(lambda b: self.c.functions.clientIdOf(c).call(block_identifier=b)) for c in cs},
                "validators": list(vs), "quorum": q, "sealed": s}


def deploy_registry(owner: Sender, abi, bytecode, quorum: int, *, clients: dict, aggregator: str,
                    gateway: str, validators: list[str]) -> Registry:
    """clients: client_id -> address. Deploys, registers every role, seals."""
    w3 = owner.w3
    row = owner.send(w3.eth.contract(abi=abi, bytecode=bytecode).constructor(quorum), "deploy")
    assert row["status"] == 1, row
    reg = Registry(w3, row["contract_address"], abi)
    f = reg.c.functions
    for cid, addr in clients.items():
        assert owner.send(f.registerClient(addr, cid), "register_client")["status"] == 1
    for addr in validators:
        assert owner.send(f.registerValidator(addr), "register_validator")["status"] == 1
    assert owner.send(f.setAggregator(aggregator), "set_aggregator")["status"] == 1
    assert owner.send(f.setGateway(gateway), "set_gateway")["status"] == 1
    assert owner.send(f.seal(), "seal")["status"] == 1
    return reg


# ------------------------------------------------------------------ fl_loop ledger
def global_metadata(aggregation_rule, weights, client_update_hashes, evidence_hash) -> str:
    # Same serialisation as src/purechain_adapter.py submit_global.
    return json.dumps({"aggregation_rule": aggregation_rule, "weights": weights,
                       "client_update_hashes": client_update_hashes,
                       "evidence_hash": evidence_hash}, sort_keys=True)


class LiveChain:
    """MockPureChain-compatible ledger backed by FLAuditRegistry on a live chain."""

    def __init__(self, reg: Registry, client_senders: dict, aggregator: Sender, quorum: int,
                 ledger_path: str, num_validators: int = 4):
        from src.mock_chain import Ledger
        self.reg, self.clients, self.aggregator = reg, client_senders, aggregator
        self.quorum, self.num_validators, self.ledger_path = quorum, num_validators, ledger_path
        self.ledger = Ledger()
        self.contracts = {"fl_audit_registry": reg.c}
        self.round_chain_sec: dict[int, float] = {}

    # fl_loop's purechain branch calls deploy(); contracts are already deployed and sealed.
    def deploy(self, force_redeploy: bool = False) -> None:
        return None

    def _acc(self, r, sec):
        self.round_chain_sec[r] = self.round_chain_sec.get(r, 0.0) + sec

    def submit_update(self, round_: int, client_id: str, update_hash: str) -> float:
        from src.mock_chain import UpdateEntry
        row = self.clients[client_id].send(self.reg.c.functions.submitUpdate(round_, b32(update_hash)),
                                           "update", meta={"round": round_, "client_id": client_id})
        if row["status"] != 1:
            raise RuntimeError(f"update tx failed: {row}")
        self.ledger.updates.append(UpdateEntry(round_, client_id, update_hash, time.time()))
        self._acc(round_, row["latency_sec"])
        self._flush()
        return row["latency_sec"]

    def submit_global(self, round_: int, global_model_hash: str, aggregation_rule: str, weights: dict,
                      client_update_hashes: dict, evidence_hash: str = "") -> float:
        from src.mock_chain import GlobalEntry
        meta = global_metadata(aggregation_rule, weights, client_update_hashes, evidence_hash)
        row = self.aggregator.send(self.reg.c.functions.submitGlobal(round_, b32(global_model_hash), meta),
                                   "global", meta={"round": round_, "metadata_bytes": len(meta.encode())})
        if row["status"] != 1:
            raise RuntimeError(f"global tx failed: {row}")
        self.ledger.globals_.append(GlobalEntry(round_, global_model_hash, aggregation_rule, weights,
                                                client_update_hashes, time.time(), evidence_hash))
        self._acc(round_, row["latency_sec"])
        self._flush()
        return row["latency_sec"]

    def submit_verdict(self, *a, **k):
        raise RuntimeError("E8: verdicts are sent by the validator processes, not the coordinator")

    def mirror_verdict(self, validator_id: str, address: str, verdict, tx: dict) -> float:
        """Check that the validator's own verdict transaction is on chain, then mirror it."""
        from src.mock_chain import VerdictEntry
        w3 = self.reg.w3
        seen(tx["block"])
        t = pinned(lambda b: w3.eth.get_transaction(tx["tx_hash"]))
        r = pinned(lambda b: w3.eth.get_transaction_receipt(tx["tx_hash"]))
        if not (r["status"] == 1 and t["from"] == address and t["to"] == self.reg.address):
            raise RuntimeError(f"verdict tx of {validator_id} not found as expected on chain")
        self.ledger.verdicts.append(VerdictEntry(verdict.round, validator_id, verdict.verdict,
                                                 verdict.recomputed_hash, verdict.reported_hash, time.time()))
        self._acc(verdict.round, tx["latency_sec"])
        self._flush()
        return tx["latency_sec"]

    def finalize_round(self, round_: int):
        from src.mock_chain import RoundOutcome
        r = self.reg.round(round_)
        fin = r["status"] == "FINALIZED"
        o = RoundOutcome(round_, fin, r["accepted"] if fin else None, r["n_ok"], r["n_reject"], time.time())
        self.ledger.outcomes.append(o)
        self._flush()
        return o

    def get_global(self, round_: int):
        for g in reversed(self.ledger.globals_):
            if g.round == round_:
                return g
        return None

    def get_updates_for_round(self, round_: int):
        return [u for u in self.ledger.updates if u.round == round_]

    def get_outcomes(self, round_: int):
        return [o for o in self.ledger.outcomes if o.round == round_]

    def _flush(self) -> None:
        from dataclasses import asdict
        if not os.path.isdir(os.path.dirname(self.ledger_path)):
            return
        payload = {"updates": [asdict(u) for u in self.ledger.updates],
                   "globals": [asdict(g) for g in self.ledger.globals_],
                   "verdicts": [asdict(v) for v in self.ledger.verdicts],
                   "outcomes": [asdict(o) for o in self.ledger.outcomes],
                   "config": {"num_validators": self.num_validators, "quorum": self.quorum,
                              "backend": "purechain_live_FLAuditRegistry",
                              "contract": self.reg.address}}
        tmp = self.ledger_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, self.ledger_path)


# ------------------------------------------------------------------ prediction records
class ModelCache:
    def __init__(self):
        self._m = {}

    def get(self, checkpoint: str, config_path: str):
        if checkpoint not in self._m:
            import yaml
            from src import model_binding as mb
            from src.fgat_v3_federated import load_run_checkpoint_v3
            from src.model import build_model_from_config
            with open(config_path) as f:
                cfg = yaml.safe_load(f)
            model, side = load_run_checkpoint_v3(checkpoint, lambda: build_model_from_config(cfg))
            ident = mb.ActiveModelIdentity(
                state_digest=side["model_state_sha256"], raw_state_sha256=side["model_state_raw_sha256"],
                origin=side["model_origin"], accepted_round=side["model_accepted_round"])
            mb.check_model_identity(model, ident)
            model.eval()
            self._m[checkpoint] = (model, ident)
        return self._m[checkpoint]


def compute_record(model, ident, path: str, start: int, end: int, function_id: str) -> dict:
    """Read source -> parse -> FunctionGATv3 graph -> bound inference -> record (as E6)."""
    import torch
    from torch_geometric.data import Batch
    from src import graph_v3 as G
    from src import model_binding as mb
    from src.model_dispatch import graph_forward
    with open(path if os.path.isabs(path) else os.path.join(REPO, path), "rb") as f:
        raw = f.read()
    ctx = G.FileContext(raw)
    node = next(n for n in G.function_nodes(ctx.tree.root_node) if (n.start_byte, n.end_byte) == (start, end))
    data = G.to_data(G.build_function(ctx, node))
    with mb.bound_inference(model, ident):
        logits, _ = graph_forward(model, Batch.from_data_list([data]))
        probs = torch.softmax(logits[0], 0)
    rec = {"function_id": function_id, "source_sha256": hashlib.sha256(raw).hexdigest(),
           "model_input_sha256": G.model_input_hash(data), "model_state_sha256": ident.state_digest,
           "pred": int(torch.argmax(probs)), "probs": [round(float(p), 6) for p in probs]}
    rec["record_sha256"] = hashlib.sha256(canonical(rec)).hexdigest()
    return rec


# ------------------------------------------------------------------ validator processes
def send_msg(sock, obj):
    data = json.dumps(obj, sort_keys=True).encode()
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_msg(sock):
    def exact(n):
        buf = b""
        while len(buf) < n:
            c = sock.recv(n - len(buf))
            if not c:
                raise ConnectionError("closed")
            buf += c
        return buf
    (n,) = struct.unpack(">I", exact(4))
    return json.loads(exact(n))


def serve(validator_id: str) -> None:
    """One validator: own account (in memory), own chain reads, own verdict transactions."""
    import torch
    torch.set_num_threads(1)
    from src.evidence_policy import V3_EVIDENCE_POLICY
    from src.mock_chain import GlobalEntry, MockPureChain, UpdateEntry
    from src.validator import Validator
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    print(json.dumps({"validator_id": validator_id, "pid": os.getpid(), "port": srv.getsockname()[1]}),
          flush=True)
    sys.stdout = sys.stderr  # nothing else may be written to the handshake pipe
    conn, _ = srv.accept()
    models = ModelCache()
    reg = sender = None
    view_dir = tempfile.mkdtemp(prefix=f"e8_{validator_id}_")
    while True:
        try:
            req = recv_msg(conn)
        except ConnectionError:
            break
        op = req.get("op")
        seen(req.get("min_block", 0))
        try:
            if op == "stop":
                send_msg(conn, {"ok": True})
                break
            if op == "attach":
                # A fresh account per deployment, generated here and never exported.
                w3 = connect(req["rpc"])
                reg = Registry(w3, req["address"], req["abi"]) if req.get("address") else None
                acct = new_account()
                sender = Sender(w3, acct, validator_id)
                send_msg(conn, {"ok": True, "address": acct.address})
            elif op == "set_contract":
                reg = Registry(sender.w3, req["address"], req["abi"])
                sender.nonce = max(sender.w3.eth.get_transaction_count(sender.address, "pending")
                                   for _ in range(6))
                send_msg(conn, {"ok": True})
            elif op == "verify":
                R = req["round"]
                t0 = time.perf_counter()
                rd = reg.round(R)
                ups = reg.updates(R)
                read_sec = time.perf_counter() - t0
                meta = json.loads(rd["metadata"]) if rd["metadata"] else {}
                chain = MockPureChain(os.path.join(view_dir, "view.json"), 4, 3)
                chain.ledger.updates = [UpdateEntry(R, u["client_id"], u["hash"], 0.0) for u in ups]
                if rd["status"] != "NONE":
                    chain.ledger.globals_ = [GlobalEntry(R, rd["posted"], meta.get("aggregation_rule", ""),
                                                         meta.get("weights", {}),
                                                         meta.get("client_update_hashes", {}), 0.0,
                                                         meta.get("evidence_hash", ""))]
                v = Validator(validator_id=validator_id, artifact_dir=req["artifact_dir"], krum_f=1,
                              require_metadata=True, evidence_policy=V3_EVIDENCE_POLICY)
                t1 = time.perf_counter()
                verdict = v.verify_round(R, chain)
                replay_sec = time.perf_counter() - t1
                mode = req.get("mode", "honest")
                if mode == "always_ok":
                    out, rec, reason = "OK", rd["posted"], "byzantine_always_ok"
                elif mode == "always_reject":
                    out, rec, reason = "REJECT", "", "byzantine_always_reject"
                else:
                    out, rec, reason = verdict.verdict, verdict.recomputed_hash, verdict.reason
                tx = sender.send(reg.c.functions.submitVerdict(R, 1 if out == "OK" else 2, b32(rec),
                                                               b32(rd["posted"])),
                                 "verdict", meta={"round": R, "verdict": out, "mode": mode})
                send_msg(conn, {"ok": True, "verdict": out, "reason": reason, "recomputed": rec,
                                "reported": rd["posted"], "weights_source": verdict.weights_source,
                                "honest_verdict": verdict.verdict, "honest_reason": verdict.reason,
                                "chain_read_sec": read_sec, "replay_sec": replay_sec, "tx": tx})
            elif op == "raw":
                # Probe: send an arbitrary call from this validator's account with fixed gas.
                fn = getattr(reg.c.functions, req["method"])(*[b32(a[4:]) if isinstance(a, str)
                                                               and a.startswith("b32:") else a
                                                               for a in req["args"]])
                tx = sender.send(fn, "probe:" + req["label"], gas=PROBE_GAS, meta={"probe": req["label"]})
                send_msg(conn, {"ok": True, "tx": tx})
            elif op in ("confirm_finding", "confirm_closure"):
                fid = b32(req["finding_id"])
                f = reg.finding(fid)
                acc = reg.round(f["round"])["accepted"]
                model, ident = models.get(os.path.join(REPO, req["checkpoint"]), os.path.join(REPO, req["config"]))
                digest_ok = ident.state_digest == f["model_digest"] == acc
                rec = compute_record(model, ident, req["path"], req["start_byte"], req["end_byte"],
                                     req["function_id"])
                target = f["record_digest"] if op == "confirm_finding" else f["reassess_digest"]
                match = digest_ok and rec["record_sha256"] == target
                tx = None
                # A vote after the quorum decision would revert; it is reproduced but not sent.
                state_now = reg.finding(fid)["state"]
                open_state = "REPORTED" if op == "confirm_finding" else "PATCHED"
                skipped = match and state_now != open_state
                if match and not skipped:
                    method = "confirmFinding" if op == "confirm_finding" else "confirmClosure"
                    tx = sender.send(getattr(reg.c.functions, method)(fid, b32(rec["record_sha256"])),
                                     method, meta={"finding_id": req["finding_id"]})
                send_msg(conn, {"ok": True, "model_digest_matches_chain": digest_ok, "record": rec,
                                "match": match, "tx": tx, "skipped_state": state_now if skipped else None})
            else:
                send_msg(conn, {"ok": False, "error": f"unknown op {op}"})
        except Exception as e:  # noqa: BLE001
            send_msg(conn, {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"})


class ValidatorPool:
    """Starts n validator processes (no owner key in their environment)."""

    def __init__(self, n: int = 4):
        env = {k: v for k, v in os.environ.items() if k != "PURECHAIN_PRIVATE_KEY"}
        env.update(OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
        self.procs, self.socks, self.info = [], [], []
        for i in range(n):
            vid = f"validator_{i:02d}"
            p = subprocess.Popen([sys.executable, "-B", "-W", "ignore", os.path.abspath(__file__),
                                  "--serve", vid], cwd=REPO, env=env, stdout=subprocess.PIPE, text=True)
            info = json.loads(p.stdout.readline())
            s = socket.create_connection(("127.0.0.1", info["port"]))
            self.procs.append(p)
            self.socks.append(s)
            self.info.append(info)

    def request(self, i: int, msg: dict) -> dict:
        send_msg(self.socks[i], {**msg, "min_block": last_block()})
        r = recv_msg(self.socks[i])
        if not r.get("ok"):
            raise RuntimeError(f"validator_{i:02d}: {r.get('error')}")
        if isinstance(r.get("tx"), dict):
            seen(r["tx"].get("block"))
        return r

    def attach(self, rpc: str = RPC) -> list[str]:
        """Each process creates a fresh account; returns the addresses."""
        return [self.request(i, {"op": "attach", "rpc": rpc})["address"] for i in range(len(self.socks))]

    def set_contract(self, reg: Registry, abi) -> None:
        for i in range(len(self.socks)):
            self.request(i, {"op": "set_contract", "address": reg.address, "abi": abi})

    def stop(self) -> None:
        for i, s in enumerate(self.socks):
            try:
                self.request(i, {"op": "stop"})
            except Exception:  # noqa: BLE001
                pass
            s.close()
        for p in self.procs:
            p.wait(timeout=30)


class ValidatorProxy:
    """Stands in for src.validator.Validator inside fl_loop; the work happens in a process."""

    def __init__(self, pool: ValidatorPool, index: int, address: str, artifact_dir: str,
                 mode: str = "honest", log: list | None = None):
        self.pool, self.index, self.address = pool, index, address
        self.validator_id = f"validator_{index:02d}"
        self.artifact_dir, self.mode = artifact_dir, mode
        self.log = log if log is not None else []
        self.last = None

    def verify_round(self, round_: int, chain):
        from src.validator import ValidatorVerdict
        r = self.pool.request(self.index, {"op": "verify", "round": round_,
                                           "artifact_dir": self.artifact_dir, "mode": self.mode})
        self.last = r
        self.log.append({"validator_id": self.validator_id, "round": round_,
                         **{k: r[k] for k in ("verdict", "reason", "honest_verdict", "honest_reason",
                                              "chain_read_sec", "replay_sec")}, "tx": r["tx"]})
        return ValidatorVerdict(validator_id=self.validator_id, round=round_, verdict=r["verdict"],
                                reason=r["reason"], recomputed_hash=r["recomputed"],
                                reported_hash=r["reported"], weights_source=r["weights_source"])

    def commit_verdict(self, verdict, chain) -> float:
        return chain.mirror_verdict(self.validator_id, self.address, verdict, self.last["tx"])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--serve":
        enable_web3()
        serve(sys.argv[2])
    else:
        sys.exit("usage: iotj_live_chain.py --serve VALIDATOR_ID")
