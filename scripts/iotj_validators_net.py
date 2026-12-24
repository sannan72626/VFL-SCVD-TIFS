"""E10: the E5 quorum scenarios with validators on separate physical hosts.

Pre-registered in iotj_experiments/e10/PROTOCOL_E10.md. The coordinator is the
unchanged main() of scripts/iotj_validators.py (same nine scenarios, admission
rules, nonce binding and 3-of-4 tally on a MockPureChain). Only the transport
differs, by replacing its local Proc class with RemoteProc:

  * each validator is a long-lived process on its own host, started over SSH,
    listening on a TCP port and accepting one connection, from the coordinator's
    address only;
  * its Ed25519 key is generated in memory at start-up and never leaves the
    process. The public key is written to a hello file that the operator copies
    over SSH (an authenticated channel, standing in for on-chain registration)
    into hosts.json. On connection, the coordinator checks that the validator
    signs a fresh challenge with that key;
  * per request, the coordinator sends the scenario's ledger entries and the
    round's artifact files (client states and metadata) over the connection, as a
    shared artifact store would serve them. The validator writes them to a fresh
    local directory and runs the unmodified src.validator.Validator.verify_round
    on it. Its own hash checks against the ledger, not the transport, decide the
    verdict.

No src/ change. PURECHAIN_PRIVATE_KEY is not used.

Usage:
  validator: python scripts/iotj_validators_net.py --serve validator_00 --port 47110 \
                 --allow 192.168.63.144 --workdir ~/e10/work
  coordinator: python scripts/iotj_validators_net.py --hosts hosts.json --run-dir RUN \
                 --out DIR [--rounds 1-5] [--concurrent]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import secrets
import shutil
import socket
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import iotj_validators as base  # noqa: E402  (framing, canonical, verify_sig, main)

FILE_RE = re.compile(r"^round\d{3}_client_\d{2}(\.pt|_meta\.json|_evidence\.json)$")
MAX_FILE = 64 * 1024 * 1024


def recv_bytes(sock, n: int) -> bytes:
    """Receive exactly n bytes into a preallocated buffer (base.recv_exact is
    quadratic for multi-megabyte payloads, which would inflate transfer times)."""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], min(n - got, 1 << 20))
        if not k:
            raise ConnectionError("closed")
        got += k
    return bytes(buf)


# ----------------------------------------------------------------- validator
def serve(validator_id: str, port: int, allow: str, workdir: str, threads: int) -> None:
    import torch
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization
    from src.validator import Validator
    from src.evidence_policy import V3_EVIDENCE_POLICY
    from src.mock_chain import MockPureChain, UpdateEntry, GlobalEntry

    torch.set_num_threads(threads)
    workdir = os.path.abspath(os.path.expanduser(workdir))
    os.makedirs(workdir, exist_ok=True)
    key = Ed25519PrivateKey.generate()          # never leaves this process
    pub = key.public_key().public_bytes(serialization.Encoding.Raw,
                                        serialization.PublicFormat.Raw).hex()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(4)
    srv.settimeout(3600)                        # give up if nobody connects within an hour
    import cryptography
    hello = {"validator_id": validator_id, "pid": os.getpid(), "hostname": socket.gethostname(),
             "port": port, "public_key": pub, "python": platform.python_version(),
             "machine": platform.machine(), "torch": torch.__version__,
             "cryptography": cryptography.__version__, "threads": threads, "allow": allow}
    with open(os.path.join(workdir, f"hello_{validator_id}.json"), "w") as f:
        json.dump(hello, f)
    print(json.dumps(hello), flush=True)
    while True:
        conn, addr = srv.accept()
        if addr[0] == allow:
            break
        print(json.dumps({"refused_connection_from": addr[0]}), flush=True)
        conn.close()
    srv.close()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.settimeout(3600)
    seq = 0
    while True:
        try:
            req = base.recv_msg(conn)
        except (ConnectionError, socket.timeout):
            break
        op = req.get("op")
        if op == "stop":
            break
        if op == "hello":
            sig = key.sign(bytes.fromhex(req["challenge"])).hex()
            base.send_msg(conn, {**hello, "challenge_sig": sig})
            continue
        if op == "ping":
            base.send_msg(conn, {"pong": req.get("i")})
            continue
        if op == "probe":
            t0 = time.perf_counter()
            recv_bytes(conn, int(req["size"]))
            base.send_msg(conn, {"recv_sec": time.perf_counter() - t0})
            continue
        if op != "verify":
            base.send_msg(conn, {"error": f"unknown op {op!r}"})
            continue
        seq += 1
        t_recv0 = time.perf_counter()
        rdir = os.path.join(workdir, f"req_{seq:05d}")
        os.makedirs(rdir)
        nbytes = 0
        for fmeta in req["files"]:
            name, size = fmeta["name"], int(fmeta["size"])
            if not FILE_RE.match(name) or not 0 <= size <= MAX_FILE:
                raise ValueError(f"refused artifact name or size: {name!r} {size}")
            data = recv_bytes(conn, size)
            with open(os.path.join(rdir, name), "wb") as f:
                f.write(data)
            nbytes += size
        recv_sec = time.perf_counter() - t_recv0
        t_srv = time.perf_counter()
        led = req["ledger"]
        chain = MockPureChain(os.path.join(workdir, f"{validator_id}_view.json"), 4, 3)
        chain.ledger.updates = [UpdateEntry(**u) for u in led["updates"]]
        chain.ledger.globals_ = [GlobalEntry(**g) for g in led["globals"]]
        v = Validator(validator_id=validator_id, artifact_dir=rdir,
                      krum_f=1, require_metadata=True, evidence_policy=V3_EVIDENCE_POLICY)
        t0 = time.perf_counter()
        verdict = v.verify_round(req["round"], chain)
        replay_sec = time.perf_counter() - t0
        reported = verdict.reported_hash
        mode = req.get("mode", "honest")
        if mode == "always_ok":        # Byzantine: approve whatever was posted
            outcome, recomputed, reason = "OK", reported, "byzantine_always_ok"
        elif mode == "always_reject":  # Byzantine: veto everything
            outcome, recomputed, reason = "REJECT", "", "byzantine_always_reject"
        else:
            outcome, recomputed, reason = verdict.verdict, verdict.recomputed_hash, verdict.reason
        payload = {"run_id": req["run_id"], "session": req["session"], "scenario": req["scenario"],
                   "round": req["round"], "nonce": req["nonce"], "validator_id": validator_id,
                   "verdict": outcome, "recomputed_hash": recomputed,
                   "reported_hash": reported, "reason": reason}
        t1 = time.perf_counter()
        sig = key.sign(base.canonical(payload)).hex()
        sign_sec = time.perf_counter() - t1
        shutil.rmtree(rdir)
        # server_sec starts after the artifacts have arrived, so the coordinator's
        # rtt - server_sec is the network share (request, artifacts and reply).
        base.send_msg(conn, {"payload": payload, "signature": sig, "public_key": pub,
                             "replay_sec": replay_sec, "sign_sec": sign_sec,
                             "honest_verdict": verdict.verdict, "honest_reason": verdict.reason,
                             "recv_sec": recv_sec, "bytes": nbytes,
                             "server_sec": time.perf_counter() - t_srv})
    conn.close()


# ----------------------------------------------------------------- coordinator
HOSTS: dict = {}
LOG_LOCK = threading.Lock()
LOGS: dict = {}


def _log(name: str, rec: dict) -> None:
    with LOG_LOCK:
        LOGS[name].write(json.dumps(rec) + "\n")
        LOGS[name].flush()


class RemoteProc:
    """Drop-in for iotj_validators.Proc: same vid/pid/port/public_key/ask/stop."""

    def __init__(self, vid, view_dir, env):  # view_dir/env unused: the view lives on the host
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        h = HOSTS[vid]
        self.vid, self.label = vid, h["label"]
        self.port, self.public_key = h["port"], h["public_key"]
        self.sock = socket.create_connection((h["host"], h["port"]), timeout=900)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        challenge = secrets.token_hex(32)
        base.send_msg(self.sock, {"op": "hello", "challenge": challenge})
        hello = base.recv_msg(self.sock)
        if hello["public_key"] != h["public_key"] or hello["validator_id"] != vid:
            raise RuntimeError(f"{vid}: key or id differs from the registered one")
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(h["public_key"])).verify(
            bytes.fromhex(hello["challenge_sig"]), bytes.fromhex(challenge))
        self.pid = f"{h['label']}:{hello['pid']}"
        # Link probe: 20 small round trips and one 64 MiB transfer.
        rtts = []
        for i in range(20):
            t0 = time.perf_counter()
            base.send_msg(self.sock, {"op": "ping", "i": i})
            base.recv_msg(self.sock)
            rtts.append(time.perf_counter() - t0)
        size = 64 * 1024 * 1024
        blob = os.urandom(size)
        t0 = time.perf_counter()
        base.send_msg(self.sock, {"op": "probe", "size": size})
        self.sock.sendall(blob)
        pr = base.recv_msg(self.sock)
        wall = time.perf_counter() - t0
        _log("link", {"validator_id": vid, "label": self.label, "host": h["host"],
                      "hello": {k: hello[k] for k in hello if k != "challenge_sig"},
                      "ping_ms_median": sorted(rtts)[10] * 1e3, "ping_ms_max": max(rtts) * 1e3,
                      "probe_bytes": size, "probe_wall_sec": wall,
                      "probe_recv_sec": pr["recv_sec"], "probe_MBps": size / wall / 1e6})

    def ask(self, req):
        with open(req["ledger_path"]) as f:
            ledger = json.load(f)
        r, adir = req["round"], req["artifact_dir"]
        names = sorted(fn for fn in os.listdir(adir) if fn.startswith(f"round{r:03d}_"))
        blobs = []
        for fn in names:                          # read before timing
            with open(os.path.join(adir, fn), "rb") as f:
                blobs.append(f.read())
        wire = {k: v for k, v in req.items() if k not in ("ledger_path", "artifact_dir")}
        wire["ledger"] = {"updates": ledger["updates"], "globals": ledger["globals"]}
        wire["files"] = [{"name": n, "size": len(b)} for n, b in zip(names, blobs)]
        t0 = time.perf_counter()
        base.send_msg(self.sock, wire)
        for b in blobs:
            self.sock.sendall(b)
        resp = base.recv_msg(self.sock)
        resp["rtt_sec"] = time.perf_counter() - t0
        _log("transfer", {"validator_id": self.vid, "label": self.label,
                          "scenario": req["scenario"], "round": r, "mode": req.get("mode"),
                          "bytes": resp["bytes"], "n_files": len(names),
                          "recv_sec": resp["recv_sec"], "replay_sec": resp["replay_sec"],
                          "sign_sec": resp["sign_sec"], "server_sec": resp["server_sec"],
                          "rtt_sec": resp["rtt_sec"],
                          "network_sec": resp["rtt_sec"] - resp["server_sec"],
                          "verdict": resp["payload"]["verdict"],
                          "honest_verdict": resp["honest_verdict"],
                          "honest_reason": resp["honest_reason"]})
        return resp

    def stop(self):
        try:
            base.send_msg(self.sock, {"op": "stop"})
        except OSError:
            pass
        self.sock.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve")
    ap.add_argument("--port", type=int, default=47110)
    ap.add_argument("--allow")
    ap.add_argument("--workdir", default="~/e10/work")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hosts")
    ap.add_argument("--run-dir")
    ap.add_argument("--out")
    ap.add_argument("--rounds", default="1-5")
    ap.add_argument("--concurrent", action="store_true")
    a = ap.parse_args()
    if a.serve:
        if not a.allow:
            ap.error("--serve needs --allow <coordinator address>")
        serve(a.serve, a.port, a.allow, a.workdir, a.threads)
        return
    os.environ.pop("PURECHAIN_PRIVATE_KEY", None)
    with open(a.hosts) as f:
        HOSTS.update(json.load(f))
    assert sorted(HOSTS) == [f"validator_{i:02d}" for i in range(4)], sorted(HOSTS)
    out = os.path.abspath(a.out)
    if os.path.exists(os.path.join(out, "summary.json")):
        sys.exit(f"{out} already holds a summary; not overwriting")
    os.makedirs(out, exist_ok=True)
    LOGS["link"] = open(os.path.join(out, "link.jsonl"), "w")
    LOGS["transfer"] = open(os.path.join(out, "transfer.jsonl"), "w")
    shutil.copy(a.hosts, os.path.join(out, "hosts.json"))
    base.Proc = RemoteProc                      # the only change to the E5 coordinator
    sys.argv = [sys.argv[0], "--run-dir", a.run_dir, "--out", out, "--rounds", a.rounds] + \
        (["--concurrent"] if a.concurrent else [])
    t0 = time.time()
    base.main()
    with open(os.path.join(out, "wall.json"), "w") as f:
        json.dump({"wall_sec": time.time() - t0, "coordinator": platform.node(),
                   "python": platform.python_version()}, f)
    for fh in LOGS.values():
        fh.close()


if __name__ == "__main__":
    main()
