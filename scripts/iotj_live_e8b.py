"""E8b (iotj_experiments/PROTOCOL_E8.md section 4): adversarial scenarios on live PureChain.

Six scenarios (B1-B6), each with a fresh FLAuditRegistry deployment and fresh role
accounts, replaying round 1 of the recorded mock-ledger run iotj_seed20261201_fedavg
(its artifact store is read-only; B6 tampers with a temporary copy). Ten probes (P1-P10)
are sent as mined transactions with a fixed gas limit. Outcome: matches out of 16.

The owner key is read from PURECHAIN_PRIVATE_KEY, used for deployment/registration only,
and removed from os.environ before the validator processes are started; it is never
printed or written. Results: iotj_experiments/results/e8/e8b.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iotj_live_chain as L  # noqa: E402

REPO = L.REPO
RUN = os.path.join(REPO, "iotj_experiments/runs/seeds/iotj_seed20261201_fedavg/results")
OUT = os.path.join(REPO, "iotj_experiments/results/e8")

SCENARIOS = {
    "B1": {"tamper_digest": False, "modes": ["honest"] * 4, "tamper_artifact": False, "expect": "FINALIZED"},
    "B2": {"tamper_digest": True, "modes": ["honest"] * 4, "tamper_artifact": False, "expect": "REJECTED"},
    "B3": {"tamper_digest": True, "modes": ["always_ok"] + ["honest"] * 3, "tamper_artifact": False,
           "expect": "REJECTED"},
    "B4": {"tamper_digest": False, "modes": ["always_reject"] + ["honest"] * 3, "tamper_artifact": False,
           "expect": "FINALIZED"},
    "B5": {"tamper_digest": True, "modes": ["always_ok"] * 3 + ["honest"], "tamper_artifact": False,
           "expect": "FINALIZED_TAMPERED"},
    "B6": {"tamper_digest": False, "modes": ["honest"] * 4, "tamper_artifact": True, "expect": "REJECTED"},
}


def flip_last_byte(h: str) -> str:
    return h[:-2] + format(int(h[-2:], 16) ^ 0x01, "02x")


def tampered_store(dst: str) -> dict:
    """Copy round-1 artifacts; change one byte in the middle of client_01's largest tensor record."""
    import struct
    import zipfile
    for name in os.listdir(os.path.join(RUN, "artifacts")):
        if name.startswith("round001_"):
            shutil.copy2(os.path.join(RUN, "artifacts", name), dst)
    p = os.path.join(dst, "round001_client_01.pt")
    info = max(zipfile.ZipFile(p).infolist(), key=lambda i: i.file_size)
    raw = bytearray(open(p, "rb").read())
    before = hashlib.sha256(raw).hexdigest()
    n, e = struct.unpack("<HH", raw[info.header_offset + 26:info.header_offset + 30])
    pos = info.header_offset + 30 + n + e + info.file_size // 2
    raw[pos] ^= 0x01
    with open(p, "wb") as f:
        f.write(raw)
    return {"file": "round001_client_01.pt", "record": info.filename, "byte_offset": pos,
            "file_sha256_before": before, "file_sha256_after": hashlib.sha256(raw).hexdigest()}


def main() -> None:
    L.enable_web3()
    from eth_account import Account
    key = os.environ.pop("PURECHAIN_PRIVATE_KEY", "")
    if not key:
        sys.exit("PURECHAIN_PRIVATE_KEY not set")
    w3 = L.connect()
    abi, bytecode, contract_sha = L.compile_registry()
    owner = L.Sender(w3, Account.from_key(key), "owner")
    del key
    with open(os.path.join(RUN, "chain_ledger.json")) as f:
        led = json.load(f)
    ups = [u for u in led["updates"] if u["round"] == 1]
    g1 = next(g for g in led["globals"] if g["round"] == 1)
    meta = L.global_metadata(g1["aggregation_rule"], g1["weights"], g1["client_update_hashes"],
                             g1["evidence_hash"])
    real = g1["global_model_hash"]
    tampered = flip_last_byte(real)

    pool = L.ValidatorPool(4)  # environment already has no owner key
    txlog: list = owner.log
    results = {"protocol": "iotj_experiments/PROTOCOL_E8.md section 4", "chain_id": w3.eth.chain_id,
               "rpc": L.RPC, "contract_source_sha256": contract_sha, "owner": owner.address,
               "replayed_run": os.path.relpath(RUN, REPO), "round": 1, "real_digest": real,
               "tampered_digest": tampered,
               "validator_processes": [{"validator_id": i["validator_id"], "pid": i["pid"]} for i in pool.info],
               "coordinator_pid": os.getpid(), "scenarios": {}, "probes": {}}
    probes = results["probes"]

    def probe(pid, row, expect_status=0):
        probes[pid] = {"tx": row, "expected_status": expect_status,
                       "match": row["status"] == expect_status}
        print(f"  {pid}: status={row['status']} reason={row.get('revert_reason', '')[-60:]}", flush=True)

    try:
        for sid, sc in SCENARIOS.items():
            print(f"== {sid}", flush=True)
            t_start = time.perf_counter()
            val_addrs = pool.attach()
            clients = {u["client_id"]: L.Sender(w3, L.new_account(), u["client_id"], txlog) for u in ups}
            agg = L.Sender(w3, L.new_account(), "aggregator", txlog)
            gw = L.Sender(w3, L.new_account(), "gateway", txlog)
            n0 = len(txlog)
            reg = L.deploy_registry(owner, abi, bytecode, 3, clients={k: s.address for k, s in clients.items()},
                                    aggregator=agg.address, gateway=gw.address, validators=val_addrs)
            deploy_rows = txlog[n0:]
            pool.set_contract(reg, abi)
            f = reg.c.functions
            for u in ups:
                row = clients[u["client_id"]].send(f.submitUpdate(1, L.b32(u["update_hash"])), "update",
                                                   meta={"round": 1, "client_id": u["client_id"]})
                assert row["status"] == 1, row
            if sid == "B1":
                probe("P3", clients["client_00"].send(f.submitUpdate(1, L.b32(ups[0]["update_hash"])),
                                                      "probe:P3", gas=L.PROBE_GAS))
                probe("P4", clients["client_00"].send(f.submitGlobal(1, L.b32(real), meta),
                                                      "probe:P4", gas=L.PROBE_GAS))
            posted = tampered if sc["tamper_digest"] else real
            row = agg.send(f.submitGlobal(1, L.b32(posted), meta), "global", meta={"round": 1})
            assert row["status"] == 1, row
            if sid == "B2":
                probe("P5", pool.request(0, {"op": "raw", "method": "submitVerdict", "label": "P5",
                                             "args": [1, 2, "b32:" + real, "b32:" + real]})["tx"])
                probe("P10", pool.request(0, {"op": "raw", "method": "submitVerdict", "label": "P10",
                                              "args": [1, 1, "b32:" + real, "b32:" + tampered]})["tx"])
                probe("P9", clients["client_00"].send(f.submitUpdate(2, L.b32(ups[0]["update_hash"])),
                                                      "probe:P9", gas=L.PROBE_GAS))
            tamper = None
            store = os.path.join(RUN, "artifacts")
            tmp = None
            if sc["tamper_artifact"]:
                tmp = tempfile.mkdtemp(prefix="e8b_store_")
                tamper = tampered_store(tmp)
                store = tmp
            verdicts = []
            for i, mode in enumerate(sc["modes"]):
                r = pool.request(i, {"op": "verify", "round": 1, "artifact_dir": store, "mode": mode})
                verdicts.append({"validator_id": f"validator_{i:02d}", "address": val_addrs[i], "mode": mode,
                                 **{k: r[k] for k in ("verdict", "reason", "honest_verdict", "honest_reason",
                                                      "recomputed", "chain_read_sec", "replay_sec")},
                                 "tx": r["tx"]})
                txlog.append(r["tx"])
                print(f"  v{i} {mode:13s} -> {r['verdict']:6s} ({r['reason']}) tx={r['tx']['status']}", flush=True)
            if tmp:
                shutil.rmtree(tmp)
            rd = reg.round(1)
            onchain = reg.verdicts(1)
            if sc["expect"] == "FINALIZED_TAMPERED":
                match = rd["status"] == "FINALIZED" and rd["accepted"] == tampered
            elif sc["expect"] == "FINALIZED":
                match = rd["status"] == "FINALIZED" and rd["accepted"] == real
            else:
                match = rd["status"] == "REJECTED"
            if sid == "B1":
                probe("P2", pool.request(0, {"op": "raw", "method": "submitVerdict", "label": "P2",
                                             "args": [1, 1, "b32:" + real, "b32:" + real]})["tx"])
                stranger = L.Sender(w3, L.new_account(), "unregistered", txlog)
                probe("P1", stranger.send(f.submitVerdict(1, 1, L.b32(real), L.b32(real)), "probe:P1",
                                          gas=L.PROBE_GAS))
                probe("P6", owner.send(f.registerValidator(stranger.address), "probe:P6", gas=L.PROBE_GAS))
                # Probe fixture: a finding on the finalized round-1 digest (not a model prediction).
                fx = [L.b32(L.sha256_hex("E8b fixture source")), L.b32(L.sha256_hex("E8b fixture function")),
                      1, L.b32(real), 1, L.b32(L.sha256_hex("E8b fixture record")), 100]
                fixture = gw.send(f.reportFinding(*fx), "fixture_finding")
                probe("P8", gw.send(f.reportFinding(*fx), "probe:P8", gas=L.PROBE_GAS))
            if sid == "B2":
                probe("P7", gw.send(f.reportFinding(L.b32(L.sha256_hex("E8b fixture source")),
                                                    L.b32(L.sha256_hex("E8b fixture function")), 1,
                                                    L.b32(tampered), 1,
                                                    L.b32(L.sha256_hex("E8b fixture record")), 100),
                                    "probe:P7", gas=L.PROBE_GAS))
            results["scenarios"][sid] = {
                "contract": reg.address, "deploy_tx": deploy_rows[0]["tx_hash"],
                "deploy_block": deploy_rows[0]["block"], "setup_txs": len(deploy_rows),
                "roles": reg.roles(), "posted": posted, "expected": sc["expect"], "round": rd,
                "onchain_verdicts": onchain, "verdicts": verdicts, "artifact_tamper": tamper,
                "match": match, "wall_sec": time.perf_counter() - t_start,
                **({"fixture_finding_tx": fixture["tx_hash"]} if sid == "B1" else {})}
            print(f"  -> {rd['status']} ok={rd['n_ok']} rej={rd['n_reject']} match={match}", flush=True)
    finally:
        pool.stop()
        os.makedirs(OUT, exist_ok=True)
        n_match = sum(s["match"] for s in results["scenarios"].values()) + sum(p["match"] for p in probes.values())
        results["outcome"] = {"matches": n_match, "of": 16,
                              "scenarios_run": len(results["scenarios"]), "probes_run": len(probes)}
        results["transactions"] = txlog
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        with open(os.path.join(OUT, f"e8b_{stamp}.json"), "w") as fh:
            json.dump(results, fh, indent=1, default=str)
        print("outcome", results["outcome"], flush=True)


if __name__ == "__main__":
    main()
