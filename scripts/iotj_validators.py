"""E5: validators as separate OS processes with separate Ed25519 keys.

Pre-registered in iotj_experiments/PROTOCOL.md (E5). No src/ change: each
validator process runs the unmodified src.validator.Validator.verify_round on
its own MockPureChain view, built from the ledger snapshot the coordinator
serves. Each process generates its own Ed25519 key in memory at start-up and
publishes only the public key; the coordinator never sees a private key.

Coordinator (this script without --serve):
  * reads the recorded ledger of a completed FedAvg run (read-only),
  * for each scenario and round sends the round's ledger entries to every
    validator over localhost TCP and collects signed verdicts,
  * admits a verdict only if (a) the key is registered, (b) the Ed25519
    signature verifies over the canonical payload, (c) the payload is bound to
    this session nonce, scenario, round and posted global hash, and (d) no
    verdict from that validator was already admitted for this round,
  * records admitted verdicts on a fresh MockPureChain per scenario and
    finalises with quorum 3 of 4.

Usage:
  python scripts/iotj_validators.py --run-dir RUN --out DIR [--rounds 1-5]
  python scripts/iotj_validators.py --serve ID --mode honest|always_ok|always_reject
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


# ----------------------------------------------------------------- framing
def send_msg(sock, obj):
    data = json.dumps(obj, sort_keys=True).encode()
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return buf


def recv_msg(sock):
    (n,) = struct.unpack(">I", recv_exact(sock, 4))
    return json.loads(recv_exact(sock, n))


def canonical(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


# ----------------------------------------------------------------- validator
def serve(validator_id: str) -> None:
    import torch  # noqa: F401  (load before timing)
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization
    from src.validator import Validator
    from src.evidence_policy import V3_EVIDENCE_POLICY
    from src.mock_chain import MockPureChain, UpdateEntry, GlobalEntry

    torch.set_num_threads(1)
    key = Ed25519PrivateKey.generate()          # never leaves this process
    pub = key.public_key().public_bytes(serialization.Encoding.Raw,
                                        serialization.PublicFormat.Raw).hex()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    print(json.dumps({"validator_id": validator_id, "pid": os.getpid(),
                      "port": srv.getsockname()[1], "public_key": pub}), flush=True)
    conn, _ = srv.accept()
    view_dir = os.environ.get("IOTJ_E5_VIEW_DIR", "/tmp")
    while True:
        try:
            req = recv_msg(conn)
        except ConnectionError:
            break
        if req.get("op") == "stop":
            break
        t_recv = time.perf_counter()
        # The validator reads the scenario's ledger file itself (the shared ledger
        # stand-in) and builds its own MockPureChain view from it.
        with open(req["ledger_path"]) as f:
            led = json.load(f)
        chain = MockPureChain(os.path.join(view_dir, f"{validator_id}_view.json"), 4, 3)
        chain.ledger.updates = [UpdateEntry(**u) for u in led["updates"]]
        chain.ledger.globals_ = [GlobalEntry(**g) for g in led["globals"]]
        v = Validator(validator_id=validator_id, artifact_dir=req["artifact_dir"],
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
        sig = key.sign(canonical(payload)).hex()
        sign_sec = time.perf_counter() - t1
        send_msg(conn, {"payload": payload, "signature": sig, "public_key": pub,
                        "replay_sec": replay_sec, "sign_sec": sign_sec,
                        "honest_verdict": verdict.verdict, "honest_reason": verdict.reason,
                        "server_sec": time.perf_counter() - t_recv})
    conn.close()


# ----------------------------------------------------------------- coordinator
class Proc:
    def __init__(self, vid, view_dir, env):
        self.vid = vid
        self.p = subprocess.Popen(
            [sys.executable, "-B", "-W", "ignore", os.path.abspath(__file__),
             "--serve", vid],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=REPO,
            env={**env, "IOTJ_E5_VIEW_DIR": view_dir})
        hello = json.loads(self.p.stdout.readline())
        self.pid, self.port, self.public_key = hello["pid"], hello["port"], hello["public_key"]
        self.sock = socket.create_connection(("127.0.0.1", self.port))

    def ask(self, req):
        t0 = time.perf_counter()
        send_msg(self.sock, req)
        resp = recv_msg(self.sock)
        resp["rtt_sec"] = time.perf_counter() - t0
        return resp

    def stop(self):
        try:
            send_msg(self.sock, {"op": "stop"})
        except OSError:
            pass
        self.sock.close()
        self.p.wait(timeout=30)


def verify_sig(pub_hex, sig_hex, payload) -> bool:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.exceptions import InvalidSignature
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex)).verify(
            bytes.fromhex(sig_hex), canonical(payload))
        return True
    except (InvalidSignature, ValueError):
        return False


def forge(payload, attacker_key):
    return attacker_key.sign(canonical(payload)).hex()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve")
    ap.add_argument("--run-dir")
    ap.add_argument("--out")
    ap.add_argument("--rounds", default="1-5")
    ap.add_argument("--concurrent", action="store_true",
                    help="query the 4 validator processes in parallel (default: one after another)")
    a = ap.parse_args()
    if a.serve:
        serve(a.serve)
        return

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization
    from src.mock_chain import MockPureChain

    lo, hi = (int(x) for x in a.rounds.split("-"))
    rounds = list(range(lo, hi + 1))
    run_results = os.path.join(a.run_dir, "results")
    art_dir = os.path.join(run_results, "artifacts")
    with open(os.path.join(run_results, "chain_ledger.json")) as f:
        recorded = json.load(f)
    for r in rounds:
        assert any(g["round"] == r for g in recorded["globals"]), f"round {r} missing"

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    work = os.path.join(out, "work")
    os.makedirs(work, exist_ok=True)

    # Tampered client artifacts: symlinks to the originals, except one client
    # per round whose state has one tensor perturbed (+1e-3) and re-saved.
    import torch
    tam_dir = os.path.join(work, "tampered_artifacts")
    if os.path.isdir(tam_dir):
        shutil.rmtree(tam_dir)
    os.makedirs(tam_dir)
    for fn in os.listdir(art_dir):
        os.symlink(os.path.join(os.path.abspath(art_dir), fn), os.path.join(tam_dir, fn))
    for r in rounds:
        fn = f"round{r:03d}_client_01.pt"
        st = torch.load(os.path.join(art_dir, fn), map_location="cpu", weights_only=True)
        k0 = sorted(k for k, v in st.items() if v.is_floating_point())[0]
        st[k0] = st[k0] + 1e-3
        os.unlink(os.path.join(tam_dir, fn))
        torch.save(st, os.path.join(tam_dir, fn))

    env = dict(os.environ)
    env.pop("PURECHAIN_PRIVATE_KEY", None)
    view_dir = os.path.join(work, "views")
    os.makedirs(view_dir, exist_ok=True)

    session = secrets.token_hex(16)
    run_id = os.path.basename(os.path.normpath(a.run_dir))
    attacker = Ed25519PrivateKey.generate()
    honest_cache: dict = {}

    def round_entries(r, tamper_global):
        ups = [u for u in recorded["updates"] if u["round"] == r]
        gl = [dict(g) for g in recorded["globals"] if g["round"] == r]
        if tamper_global:
            gl[0]["global_model_hash"] = hashlib.sha256(
                f"tampered_candidate_{r}".encode()).hexdigest()
        return ups, gl

    SCEN = [
        # name, modes, tamper_global, tampered_artifacts, injection, expected_finalized
        ("honest", ["honest"] * 4, False, False, None, True),
        ("tampered_candidate", ["honest"] * 4, True, False, None, False),
        ("tampered_client_artifact", ["honest"] * 4, False, True, None, False),
        ("byzantine_always_ok_1", ["honest"] * 3 + ["always_ok"], True, False, None, False),
        ("byzantine_always_reject_1", ["honest"] * 3 + ["always_reject"], False, False, None, True),
        ("colluding_always_ok_3", ["honest"] + ["always_ok"] * 3, True, False, None, True),
        ("forged_signature", ["honest"] * 4, True, False, "forged", False),
        ("replayed_verdict", ["honest"] * 4, True, False, "replay", False),
        ("unregistered_key", ["honest"] * 4, True, False, "unregistered", False),
    ]

    summary = []
    per_verdict = open(os.path.join(out, "verdicts.jsonl"), "w")
    # Four long-lived validator processes, each with its own key for the whole
    # session. Byzantine behaviour is injected per request (fault injection on
    # that validator's host); keys and processes stay the same, so a replayed
    # verdict carries a genuine signature from a registered key.
    procs = [Proc(f"validator_{i:02d}", view_dir, env) for i in range(4)]
    registry = {p.vid: p.public_key for p in procs}
    pids = sorted({p.pid for p in procs})
    assert len(pids) == 4 and len(set(registry.values())) == 4 and os.getpid() not in pids
    with open(os.path.join(out, "registry.json"), "w") as f:
        json.dump({"session": session, "coordinator_pid": os.getpid(),
                   "validators": {p.vid: {"pid": p.pid, "port": p.port,
                                          "public_key": p.public_key} for p in procs}},
                  f, indent=1)
    for name, modes, tamper_global, tamper_art, inj, expected in SCEN:
        ledger_path = os.path.join(work, f"ledger_{name}.json")
        chain = MockPureChain(ledger_path, num_validators=4, quorum=3)
        for r in rounds:
            ups, gl = round_entries(r, tamper_global)
            for u in ups:
                chain.submit_update(r, u["client_id"], u["update_hash"])
            g = gl[0]
            chain.submit_global(r, g["global_model_hash"], g["aggregation_rule"], g["weights"],
                                g["client_update_hashes"], g.get("evidence_hash", ""))
        for r in rounds:
            ups, gl = round_entries(r, tamper_global)
            nonce = secrets.token_hex(16)          # fresh per scenario and round
            req = {"op": "verify", "run_id": run_id, "session": session, "scenario": name,
                   "round": r, "nonce": nonce, "ledger_path": ledger_path,
                   "artifact_dir": tam_dir if tamper_art else os.path.abspath(art_dir)}
            t_round = time.perf_counter()
            if a.concurrent:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(len(procs)) as ex:
                    responses = list(ex.map(lambda pm: pm[0].ask({**req, "mode": pm[1]}),
                                            zip(procs, modes)))
            else:
                responses = [p.ask({**req, "mode": m}) for p, m in zip(procs, modes)]
            # Adversarial injections arrive at the coordinator as extra messages.
            injected = []
            if inj == "forged":
                # Attacker claims to be validators 01-03 and approves the
                # tampered hash, signing with its own key.
                for vid in ["validator_01", "validator_02", "validator_03"]:
                    pl = {"run_id": run_id, "session": session, "scenario": name, "round": r,
                          "nonce": nonce, "validator_id": vid, "verdict": "OK",
                          "recomputed_hash": gl[0]["global_model_hash"],
                          "reported_hash": gl[0]["global_model_hash"], "reason": "forged"}
                    injected.append({"payload": pl, "signature": forge(pl, attacker),
                                     "public_key": registry[vid], "injected": "forged"})
            elif inj == "replay":
                # Replay of genuine OK verdicts (valid signatures from registered
                # keys) signed in the honest scenario for the previous round; for
                # round 1, the honest round-1 verdicts signed earlier in the session.
                for resp in honest_cache.get(max(r - 1, rounds[0]), []):
                    injected.append({**resp, "injected": "replay"})
            elif inj == "unregistered":
                for j in range(3):
                    k = Ed25519PrivateKey.generate()
                    pub = k.public_key().public_bytes(serialization.Encoding.Raw,
                                                      serialization.PublicFormat.Raw).hex()
                    pl = {"run_id": run_id, "session": session, "scenario": name, "round": r,
                          "nonce": nonce, "validator_id": f"validator_x{j}", "verdict": "OK",
                          "recomputed_hash": gl[0]["global_model_hash"],
                          "reported_hash": gl[0]["global_model_hash"], "reason": "sybil"}
                    injected.append({"payload": pl, "signature": k.sign(canonical(pl)).hex(),
                                     "public_key": pub, "injected": "unregistered"})
            # Injected messages are processed first, so a replayed or forged
            # verdict would pre-empt the genuine one if admission were lax.
            admitted, refused = set(), []
            t_admit = 0.0
            for msg in injected + responses:
                pl = msg["payload"]
                vid = pl["validator_id"]
                t0 = time.perf_counter()
                reason = None
                if vid not in registry or registry[vid] != msg["public_key"]:
                    reason = "unregistered_key"
                elif not verify_sig(registry[vid], msg["signature"], pl):
                    reason = "bad_signature"
                elif (pl.get("run_id"), pl["session"], pl["scenario"], pl["round"], pl.get("nonce")) != \
                        (run_id, session, name, r, nonce) or \
                        pl["reported_hash"] != gl[0]["global_model_hash"]:
                    reason = "stale_binding"
                elif vid in admitted:
                    reason = "duplicate"
                t_admit += time.perf_counter() - t0
                rec = {"scenario": name, "round": r, "validator_id": vid,
                       "verdict": pl["verdict"], "reason": pl["reason"],
                       "injected": msg.get("injected"), "admitted": reason is None,
                       "refusal": reason, "replay_sec": msg.get("replay_sec"),
                       "sign_sec": msg.get("sign_sec"), "rtt_sec": msg.get("rtt_sec"),
                       "server_sec": msg.get("server_sec"),
                       "honest_verdict": msg.get("honest_verdict"),
                       "honest_reason": msg.get("honest_reason")}
                per_verdict.write(json.dumps(rec) + "\n")
                if reason is None:
                    admitted.add(vid)
                    chain.submit_verdict(r, vid, pl["verdict"], pl["recomputed_hash"],
                                         pl["reported_hash"])
                else:
                    refused.append(reason)
            t0 = time.perf_counter()
            outcome = chain.finalize_round(r)
            tally_sec = time.perf_counter() - t0
            round_sec = time.perf_counter() - t_round
            if name == "honest":
                honest_cache[r] = [x for x in responses if x["payload"]["verdict"] == "OK"]
            summary.append({
                "scenario": name, "round": r, "modes": modes, "validator_pids": pids,
                "finalized": outcome.finalized, "expected_finalized": expected,
                "as_expected": outcome.finalized == expected,
                "accepted_hash_is_recorded_candidate":
                    outcome.accepted_global_hash == next(
                        g["global_model_hash"] for g in recorded["globals"] if g["round"] == r)
                    if outcome.accepted_global_hash else None,
                "num_ok": outcome.num_ok, "num_reject": outcome.num_reject,
                "refused": refused, "round_sec": round_sec, "admission_sec": t_admit,
                "tally_sec": tally_sec,
                "max_replay_sec": max(x["replay_sec"] for x in responses),
                "median_replay_sec": sorted(x["replay_sec"] for x in responses)[2],
                "max_sign_sec": max(x["sign_sec"] for x in responses),
                "max_transport_sec": max(x["rtt_sec"] - x["server_sec"] for x in responses),
                "honest_reasons": sorted({x["honest_reason"] for x in responses}),
            })
            print(json.dumps({k: summary[-1][k] for k in
                              ("scenario", "round", "finalized", "expected_finalized",
                               "num_ok", "num_reject", "refused", "round_sec")}), flush=True)
    for p in procs:
        p.stop()
    per_verdict.close()
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"run_dir": a.run_dir, "session": session, "rounds": rounds, "concurrent": bool(a.concurrent),
                   "load_avg_at_end": os.getloadavg(), "rows": summary}, f, indent=1)
    ok = all(s["as_expected"] for s in summary)
    print("ALL_AS_EXPECTED" if ok else "SOME_UNEXPECTED")


if __name__ == "__main__":
    main()
