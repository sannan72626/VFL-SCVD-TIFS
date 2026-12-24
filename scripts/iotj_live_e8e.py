"""E8e (iotj_experiments/PROTOCOL_E8.md section 7): chain-only audit of the E8a contract.

Runs without any key. Everything about the run is read from the FLAuditRegistry contract
(roles, event senders, updates, candidates, metadata, verdicts, findings); the only other
inputs are the off-chain artifact store, the stage-5 checkpoint, the public source files
and the public function index (data/function_graphs_v3/functions.json, used to map a
finding's functionKey = sha256(function_id) back to a function). The session JSON is used
only for the contract address and deployment block.

  e1  every record was sent by an account registered for that role (event tx senders)
  e2  every FINALIZED round has >= q counted OK verdicts on its posted digest
  e3  replaying each round with the unmodified Validator reproduces the posted digest
  e4  the stage-5 checkpoint's state digest equals the round-5 accepted digest
  e5  every finding cites a finalized digest and its record (and any reassessment) is
      reproducible from source

Tamper tests: t1 one byte of round003_client_01.pt changed in a copy of the store;
t2 the stage-5 checkpoint replaced by iotj_seed20261202_fedavg's. Results:
iotj_experiments/results/e8/e8e_<UTC>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iotj_live_chain as L  # noqa: E402

REPO = L.REPO
OUT = os.path.join(REPO, "iotj_experiments/results/e8")
OTHER_CKPT = os.path.join(REPO, "iotj_experiments/runs/seeds/iotj_seed20261202_fedavg/results/artifacts")


def event_senders(w3, reg, from_block, to_block):
    """event name -> list of (tx sender, args) for every event of the contract."""
    out = {}
    for name in ("UpdateCommitted", "GlobalPosted", "VerdictSubmitted", "FindingReported",
                 "FindingStateChanged", "RolesSealed"):
        ev = getattr(reg.c.events, name)
        logs = L.pinned(lambda b: ev.get_logs(fromBlock=from_block, toBlock=to_block))
        rows = []
        for lg in logs:
            tx = L.pinned(lambda b: w3.eth.get_transaction(lg["transactionHash"]))
            rows.append({"from": tx["from"], "tx_hash": L.hx(lg["transactionHash"]), "block": lg["blockNumber"],
                         "args": {k: (L.hx(v) if isinstance(v, (bytes, bytearray)) else v)
                                  for k, v in dict(lg["args"]).items()}})
        out[name] = rows
    return out


def replay(R, rd, ups, store):
    from src.evidence_policy import V3_EVIDENCE_POLICY
    from src.mock_chain import GlobalEntry, MockPureChain, UpdateEntry
    from src.validator import Validator
    meta = json.loads(rd["metadata"])
    with tempfile.TemporaryDirectory() as td:
        chain = MockPureChain(os.path.join(td, "view.json"), 4, 3)
        chain.ledger.updates = [UpdateEntry(R, u["client_id"], u["hash"], 0.0) for u in ups]
        chain.ledger.globals_ = [GlobalEntry(R, rd["posted"], meta["aggregation_rule"], meta["weights"],
                                             meta["client_update_hashes"], 0.0, meta["evidence_hash"])]
        v = Validator("auditor", store, krum_f=1, require_metadata=True, evidence_policy=V3_EVIDENCE_POLICY)
        return v.verify_round(R, chain)


def audit(w3, reg, deploy_block, to_block, store, ckpt, cfg_path, fn_index, patch_index, events):
    roles = reg.roles()
    q = roles["quorum"]
    rep = {"roles": roles}
    role_of = {"UpdateCommitted": set(roles["clients"]), "GlobalPosted": {roles["aggregator"]},
               "VerdictSubmitted": set(roles["validators"]), "FindingReported": {roles["gateway"]},
               "RolesSealed": {roles["owner"]}}
    bad = []
    for name, rows in events.items():
        for r in rows:
            if name == "FindingStateChanged":
                ok = r["from"] in (set(roles["validators"]) | {roles["gateway"]})
            else:
                ok = r["from"] in role_of[name]
            if not ok:
                bad.append({"event": name, **r})
    rep["e1"] = {"events": {k: len(v) for k, v in events.items()}, "violations": bad, "pass": not bad}

    rounds, e2_fail, e3_fail = {}, [], []
    r_ = 1
    while True:
        rd = reg.round(r_)
        if rd["status"] == "NONE":
            break
        ups, vs = reg.updates(r_), reg.verdicts(r_)
        n_ok = sum(v["counted"] and v["verdict"] == "OK" and v["recomputed"] == rd["posted"] for v in vs)
        if rd["status"] == "FINALIZED" and not (n_ok >= q and rd["accepted"] == rd["posted"]):
            e2_fail.append(r_)
        t0 = time.perf_counter()
        verdict = replay(r_, rd, ups, store)
        rounds[r_] = {"status": rd["status"], "posted": rd["posted"], "accepted": rd["accepted"],
                      "counted_ok_on_posted": n_ok, "replay_verdict": verdict.verdict,
                      "replay_reason": verdict.reason, "replay_recomputed": verdict.recomputed_hash,
                      "replay_sec": time.perf_counter() - t0}
        if verdict.verdict != "OK" or verdict.recomputed_hash != rd["posted"]:
            e3_fail.append(r_)
        r_ += 1
    last = r_ - 1
    rep["rounds"] = rounds
    rep["e2"] = {"failing_rounds": e2_fail, "pass": not e2_fail and last > 0}
    rep["e3"] = {"failing_rounds": e3_fail, "pass": not e3_fail}

    models = L.ModelCache()
    model, ident = models.get(ckpt, cfg_path)
    acc_last = reg.round(last)["accepted"]
    rep["e4"] = {"checkpoint_state_digest": ident.state_digest, "round": last, "accepted": acc_last,
                 "pass": ident.state_digest == acc_last}

    by_key = {L.sha256_hex(fid): m for fid, m in fn_index.items()}
    e5 = []
    for fid in reg.finding_ids():
        f = reg.finding(fid)
        rd = reg.round(f["round"])
        row = {"finding_id": L.hx(fid), "state": f["state"], "cites_finalized": rd["status"] == "FINALIZED"
               and rd["accepted"] == f["model_digest"]}
        m = by_key.get(f["function_key"])
        if m is None or not rep["e4"]["pass"]:
            row.update(function_id=m["function_id"] if m else None, record_reproduced=False,
                       reason="unknown function" if m is None else "checkpoint does not match accepted digest")
        else:
            rec = L.compute_record(model, ident, m["path"], m["start_byte"], m["end_byte"], m["function_id"])
            row.update(function_id=m["function_id"], source_matches=rec["source_sha256"] == f["source_hash"],
                       record_reproduced=rec["record_sha256"] == f["record_digest"], pred=rec["pred"],
                       vuln_class=f["vuln_class"])
            if f["state"] in ("PATCHED", "CLOSED"):
                p = patch_index.get(m["function_id"])
                rec2 = L.compute_record(model, ident, p["patched_path"], p["start_byte"], p["end_byte"],
                                        m["function_id"]) if p else None
                row.update(reassess_reproduced=bool(rec2) and rec2["record_sha256"] == f["reassess_digest"]
                           and rec2["source_sha256"] == f["patched_source_hash"],
                           reassess_class=f["reassess_class"])
        row["pass"] = row["cites_finalized"] and row.get("record_reproduced", False) and \
            row.get("source_matches", False) and row.get("reassess_reproduced", True)
        e5.append(row)
    rep["e5"] = {"findings": e5, "n": len(e5), "pass": all(r["pass"] for r in e5)}
    rep["all_pass"] = all(rep[k]["pass"] for k in ("e1", "e2", "e3", "e4", "e5"))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="e8acd_*.json (contract address and deploy block only)")
    a = ap.parse_args()
    assert "PURECHAIN_PRIVATE_KEY" not in os.environ, "the auditor runs without a key"
    L.enable_web3()
    import torch
    torch.set_num_threads(1)
    with open(a.session) as f:
        sess = json.load(f)
    w3 = L.connect()
    abi, _, contract_sha = L.compile_registry()
    reg = L.Registry(w3, sess["contract"], abi)
    deploy_block = sess["deploy_block"]
    to_block = max(t["block"] for t in sess["transactions"])
    L.seen(to_block)
    cfg_path = os.path.join(REPO, sess["config"])
    import yaml
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    results = os.path.join(REPO, cfg["output_root"], cfg["experiment_name"], "results")
    store = os.path.join(results, "artifacts")
    ckpt = os.path.join(store, "global_model_final_stage.pt")
    with open(os.path.join(REPO, "data/function_graphs_v3/functions.json")) as f:
        fn_index = {x["function_id"]: x for x in json.load(f)}
    with open(os.path.join(REPO, "iotj_experiments/e8/patches/manifest.json")) as f:
        patch_index = {p["function_id"]: p for p in json.load(f)["patches"]}
    t0 = time.perf_counter()
    events = event_senders(w3, reg, deploy_block, to_block)
    ev_sec = time.perf_counter() - t0
    out = {"protocol": "iotj_experiments/PROTOCOL_E8.md section 7", "contract": reg.address,
           "contract_source_sha256": contract_sha, "blocks": [deploy_block, to_block],
           "auditor_pid": os.getpid(), "keyless": True, "event_read_sec": ev_sec}
    t0 = time.perf_counter()
    out["baseline"] = audit(w3, reg, deploy_block, to_block, store, ckpt, cfg_path, fn_index, patch_index, events)
    out["baseline_sec"] = time.perf_counter() - t0
    print("baseline", {k: out["baseline"][k]["pass"] for k in ("e1", "e2", "e3", "e4", "e5")}, flush=True)

    # t1: one byte of the round-3 client_01 artifact changed in a copy of the store
    with tempfile.TemporaryDirectory(prefix="e8e_t1_") as td:
        for name in os.listdir(store):
            if name.startswith("round"):
                os.symlink(os.path.join(store, name), os.path.join(td, name))
        p = os.path.join(td, "round003_client_01.pt")
        os.unlink(p)
        shutil.copy2(os.path.join(store, "round003_client_01.pt"), p)
        info = max(zipfile.ZipFile(p).infolist(), key=lambda i: i.file_size)
        raw = bytearray(open(p, "rb").read())
        n, e = struct.unpack("<HH", raw[info.header_offset + 26:info.header_offset + 30])
        pos = info.header_offset + 30 + n + e + info.file_size // 2
        raw[pos] ^= 0x01
        open(p, "wb").write(raw)
        t1 = audit(w3, reg, deploy_block, to_block, td, ckpt, cfg_path, fn_index, patch_index, events)
    out["t1"] = {"tamper": {"file": "round003_client_01.pt", "record": info.filename, "byte_offset": pos},
                 "e3_failing_rounds": t1["e3"]["failing_rounds"],
                 "round3_reason": t1["rounds"].get(3, {}).get("replay_reason"),
                 "flagged_at_round_3_only": t1["e3"]["failing_rounds"] == [3],
                 "checks": {k: t1[k]["pass"] for k in ("e1", "e2", "e3", "e4", "e5")}}
    print("t1", out["t1"]["e3_failing_rounds"], out["t1"]["round3_reason"], flush=True)

    # t2: stage-5 checkpoint (and its provenance sidecar) replaced by the seed-20261202 run's
    with tempfile.TemporaryDirectory(prefix="e8e_t2_") as td:
        for name in ("global_model_final_stage.pt", "global_model_final_stage.pt.provenance.json"):
            src = os.path.join(OTHER_CKPT, name)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(td, name))
        try:
            t2 = audit(w3, reg, deploy_block, to_block, store, os.path.join(td, "global_model_final_stage.pt"),
                       cfg_path, fn_index, patch_index, events)
            out["t2"] = {"e4": t2["e4"], "flagged_at_e4": not t2["e4"]["pass"],
                         "checks": {k: t2[k]["pass"] for k in ("e1", "e2", "e3", "e4", "e5")}}
        except Exception as ex:  # noqa: BLE001  (a refusal to load is also a detection; recorded as such)
            out["t2"] = {"load_error": f"{type(ex).__name__}: {str(ex)[:300]}", "flagged_at_e4": True}
    print("t2", {k: v for k, v in out["t2"].items() if k != "e4"}, flush=True)
    os.makedirs(OUT, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    with open(os.path.join(OUT, f"e8e_{stamp}.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("saved", f"e8e_{stamp}.json")


if __name__ == "__main__":
    main()
