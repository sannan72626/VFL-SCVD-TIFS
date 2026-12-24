"""E8a + E8c + E8d (iotj_experiments/PROTOCOL_E8.md sections 3, 5, 6) in one session.

E8a  The unmodified src.fl_loop.run trains iotj_live_s20261201_fedavg with the live
     FLAuditRegistry as its ledger: the purechain backend is resolved at runtime to the
     LiveChain adapter (role accounts already registered and sealed), and fl_loop's
     Validator objects to proxies of four separate validator processes that read each
     round from the contract and send their own verdict transactions. Installation uses
     the accepted digest read from the contract.
E8c  The gateway runs bound inference with the installed stage-5 model on every function
     of the frozen test split and reports a finding for every predicted-vulnerable
     function; each validator process reproduces the record and confirms on chain.
E8d  For VERIFIED true positives of class reentrancy/arithmetic, the gateway reassesses
     the pre-written patch (iotj_experiments/e8/patches) and calls patchFinding; the
     validators reproduce the reassessment and confirm closure.

Role keys exist only in this process and the validator processes (in memory); validator
keys are generated inside the validator processes. The owner key is removed from the
environment before anything else runs. Nothing under src/ is modified.
Results: iotj_experiments/results/e8/e8acd_<UTC>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iotj_live_chain as L  # noqa: E402

REPO = L.REPO
SRC_CFG = os.path.join(REPO, "iotj_experiments/configs/seeds/s20261201/fedavg.yaml")
LIVE_CFG = os.path.join(REPO, "iotj_experiments/configs/live/s20261201_fedavg_live.yaml")
MOCK_RUN = os.path.join(REPO, "iotj_experiments/runs/seeds/iotj_seed20261201_fedavg/results")
OUT = os.path.join(REPO, "iotj_experiments/results/e8")
PATCH_MANIFEST = os.path.join(REPO, "iotj_experiments/e8/patches/manifest.json")


def write_live_config() -> dict:
    import yaml
    with open(SRC_CFG) as f:
        cfg = yaml.safe_load(f)
    cfg["experiment_name"] = "iotj_live_s20261201_fedavg"
    cfg["output_root"] = "iotj_experiments/runs/live"
    # backend stays "mock": src/modes.py refuses any other backend for function_gat_v3 because
    # the old PureChainAdapter (single key, mirror-ledger validators, off-chain finalize) is
    # not integrated. The ledger object is replaced at runtime by LiveChain (DEVIATIONS.md D8).
    cfg["blockchain"]["private_key"] = ""
    os.makedirs(os.path.dirname(LIVE_CFG), exist_ok=True)
    with open(LIVE_CFG, "w") as f:
        f.write("# IoT-J E8a: as configs/seeds/s20261201/fedavg.yaml. blockchain.backend stays 'mock' for\n"
                "# src/modes.py; scripts/iotj_live_fl.py replaces the ledger object with the live\n"
                "# FLAuditRegistry adapter (iotj_live_chain.LiveChain) on PureChain (PROTOCOL_E8.md).\n")
        yaml.safe_dump(cfg, f, sort_keys=False)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()

    L.enable_web3()
    import torch
    from eth_account import Account
    key = os.environ.pop("PURECHAIN_PRIVATE_KEY", "")
    if not key:
        sys.exit("PURECHAIN_PRIVATE_KEY not set")
    torch.set_num_threads(a.threads)

    w3 = L.connect()
    abi, bytecode, contract_sha = L.compile_registry()
    owner = L.Sender(w3, Account.from_key(key), "owner")
    del key
    pool = L.ValidatorPool(4)
    txlog = owner.log
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    res = {"protocol": "iotj_experiments/PROTOCOL_E8.md sections 3, 5, 6", "chain_id": w3.eth.chain_id,
           "rpc": L.RPC, "contract_source_sha256": contract_sha, "owner": owner.address,
           "coordinator_pid": os.getpid(), "threads": a.threads,
           "validator_processes": [{"validator_id": i["validator_id"], "pid": i["pid"]} for i in pool.info]}

    def save():
        os.makedirs(OUT, exist_ok=True)
        res["transactions"] = txlog
        with open(os.path.join(OUT, f"e8acd_{stamp}.json"), "w") as fh:
            json.dump(res, fh, indent=1, default=str)

    try:
        # ---------------------------------------------------------------- setup
        cfg = write_live_config()
        res["config"] = os.path.relpath(LIVE_CFG, REPO)
        res["config_sha256"] = hashlib.sha256(open(LIVE_CFG, "rb").read()).hexdigest()
        val_addrs = pool.attach()
        clients = {f"client_{i:02d}": L.Sender(w3, L.new_account(), f"client_{i:02d}", txlog)
                   for i in range(cfg["clients"]["num_clients"])}
        agg = L.Sender(w3, L.new_account(), "aggregator", txlog)
        gw = L.Sender(w3, L.new_account(), "gateway", txlog)
        reg = L.deploy_registry(owner, abi, bytecode, cfg["blockchain"]["quorum"],
                                clients={k: s.address for k, s in clients.items()},
                                aggregator=agg.address, gateway=gw.address, validators=val_addrs)
        pool.set_contract(reg, abi)
        res["contract"] = reg.address
        res["deploy_tx"] = txlog[0]["tx_hash"]
        res["deploy_block"] = txlog[0]["block"]
        res["roles"] = reg.roles()
        print("contract", reg.address, "block", txlog[0]["block"], flush=True)
        save()

        # ---------------------------------------------------------------- E8a
        from src import fl_loop
        from iotj_run_fl import expected_initial_state
        out_root = os.path.join(REPO, cfg["output_root"], cfg["experiment_name"])
        results_dir = os.path.join(out_root, "results")
        artifact_dir_seen = {}
        chain = L.LiveChain(reg, clients, agg, cfg["blockchain"]["quorum"],
                            os.path.join(results_dir, cfg["blockchain"]["ledger_filename"]),
                            cfg["blockchain"]["num_validators"])
        round_marks = []
        orig_finalize = chain.finalize_round

        def finalize_round(r):
            o = orig_finalize(r)
            round_marks.append({"round": r, "t": time.perf_counter(), "finalized": o.finalized,
                                "accepted": o.accepted_global_hash, "n_ok": o.num_ok, "n_reject": o.num_reject})
            print(f"  [chain] round {r}: {'FINALIZED' if o.finalized else 'NOT FINALIZED'} "
                  f"ok={o.num_ok} rej={o.num_reject}", flush=True)
            return o
        chain.finalize_round = finalize_round

        def ledger_factory(*, ledger_path, num_validators, quorum):  # fl_loop's MockPureChain(...) call
            assert os.path.abspath(ledger_path) == os.path.abspath(chain.ledger_path)
            assert (num_validators, quorum) == (chain.num_validators, chain.quorum)
            return chain
        fl_loop.MockPureChain = ledger_factory

        from src.evidence_policy import V3_EVIDENCE_POLICY
        vlog: list = []

        def validator_factory(*, validator_id, artifact_dir, krum_f, require_metadata, evidence_policy):
            assert require_metadata and evidence_policy.name == V3_EVIDENCE_POLICY.name and krum_f == 1
            artifact_dir_seen[validator_id] = artifact_dir
            i = int(validator_id.split("_")[1])
            return L.ValidatorProxy(pool, i, val_addrs[i], os.path.abspath(artifact_dir), "honest", vlog)
        fl_loop.Validator = validator_factory

        cfg_run = fl_loop._load_config(LIVE_CFG)
        init = expected_initial_state(cfg_run)
        fl_loop.FULL_TRAINING_V1_INITIAL_STATE = init
        res["expected_initial_state"] = init
        t_run = time.perf_counter()
        fl_loop.run(cfg_run)
        run_wall = time.perf_counter() - t_run
        res["e8a_run_wall_sec"] = run_wall
        with open(os.path.join(out_root, "E8_LIVE_LEDGER.json"), "w") as fh:
            json.dump({"note": "The ledger of this run is the FLAuditRegistry contract below on live "
                               "PureChain, not a mock file; chain_ledger.json is the coordinator's mirror. "
                               "See iotj_experiments/PROTOCOL_E8.md and scripts/iotj_live_fl.py.",
                       "chain_id": res["chain_id"], "contract": reg.address, "deploy_block": res["deploy_block"],
                       "validators": res["roles"]["validators"], "quorum": res["roles"]["quorum"]}, fh, indent=1)

        with open(os.path.join(MOCK_RUN, "chain_ledger.json")) as f:
            mock = json.load(f)
        mock_acc = {o["round"]: o["accepted_global_hash"] for o in mock["outcomes"]}
        rounds = {}
        for r in range(1, cfg["federated"]["rounds"] + 1):
            rd = reg.round(r)
            rounds[r] = {**rd, "verdicts": reg.verdicts(r), "updates": reg.updates(r),
                         "mock_accepted": mock_acc.get(r), "equals_mock": rd["accepted"] == mock_acc.get(r)}
        with open(os.path.join(results_dir, "run_completion.json")) as f:
            completion = json.load(f)
        prev = t_run
        for m in round_marks:
            m["round_wall_sec"] = m["t"] - prev
            prev = m["t"]
            m["chain_tx_sec"] = chain.round_chain_sec.get(m["round"], 0.0)
            del m["t"]
        res["e8a"] = {"rounds": rounds, "round_marks": round_marks, "validator_log": vlog,
                      "run_completion": completion,
                      "a1_all_finalized_and_installed": all(v["status"] == "FINALIZED" for v in rounds.values())
                      and len(round_marks) == len(rounds),
                      "a2_digests_equal_mock": all(v["equals_mock"] for v in rounds.values())}
        print("E8a a1", res["e8a"]["a1_all_finalized_and_installed"], "a2", res["e8a"]["a2_digests_equal_mock"],
              f"wall {run_wall:.1f}s", flush=True)
        save()

        # ---------------------------------------------------------------- E8c
        R = cfg["federated"]["rounds"]
        ckpt = os.path.join(results_dir, "artifacts", "global_model_final_stage.pt")
        models = L.ModelCache()
        model, ident = models.get(ckpt, LIVE_CFG)
        acc = reg.round(R)["accepted"]
        assert ident.state_digest == acc, "installed stage-5 model differs from on-chain accepted digest"
        with open(os.path.join(REPO, "data/function_graphs_v3/functions.json")) as f:
            fns = {x["function_id"]: x for x in json.load(f)}
        with open(os.path.join(REPO, "data/splits/fgat_v3/test.json")) as f:
            test = json.load(f)["entries"]
        findings, n_pred = [], {}
        t0 = time.perf_counter()
        for e in test:
            m = fns[e["function_id"]]
            rec = L.compute_record(model, ident, m["path"], m["start_byte"], m["end_byte"], e["function_id"])
            assert rec["model_input_sha256"] == m["model_input_sha256"], e["function_id"]
            n_pred[rec["pred"]] = n_pred.get(rec["pred"], 0) + 1
            if rec["pred"] > 0:
                findings.append({"function_id": e["function_id"], "label": e["label"], "path": m["path"],
                                 "start_byte": m["start_byte"], "end_byte": m["end_byte"], "record": rec})
        infer_sec = time.perf_counter() - t0
        print(f"E8c: {len(test)} functions, predicted per class {n_pred}, {len(findings)} findings", flush=True)
        f_ = reg.c.functions
        for fd in findings:
            rec = fd["record"]
            fk = L.sha256_hex(fd["function_id"])
            conf = int(round(100 * rec["probs"][rec["pred"]]))
            row = gw.send(f_.reportFinding(L.b32(rec["source_sha256"]), L.b32(fk), R, L.b32(acc), rec["pred"],
                                           L.b32(rec["record_sha256"]), conf),
                          "report_finding", meta={"function_id": fd["function_id"]})
            fid = L.pinned(lambda b: f_.findingId(L.b32(rec["source_sha256"]), L.b32(fk), R,
                                                  L.b32(acc)).call(block_identifier=b))
            fd.update(function_key=fk, finding_id=L.hx(fid), report_tx=row, confirmations=[])
            for i in range(4):
                r = pool.request(i, {"op": "confirm_finding", "finding_id": L.hx(fid), "checkpoint": ckpt,
                                     "config": LIVE_CFG, "path": fd["path"], "start_byte": fd["start_byte"],
                                     "end_byte": fd["end_byte"], "function_id": fd["function_id"]})
                fd["confirmations"].append({"validator_id": f"validator_{i:02d}", "match": r["match"],
                                            "model_digest_matches_chain": r["model_digest_matches_chain"],
                                            "record_sha256": r["record"]["record_sha256"],
                                            "skipped_state": r["skipped_state"], "tx": r["tx"]})
                if r["tx"]:
                    txlog.append(r["tx"])
            fd["state"] = reg.finding(fid)["state"]
            print(f"  {fd['function_id']}: pred={rec['pred']} label={fd['label']} -> {fd['state']}", flush=True)
        onchain_ids = reg.finding_ids()
        res["e8c"] = {"test_functions": len(test), "predicted_per_class": n_pred, "gateway_infer_sec": infer_sec,
                      "findings": findings, "published": len(findings), "distinct_onchain": len(set(onchain_ids)),
                      "c1_distinct_equals_published": len(set(onchain_ids)) == len(findings),
                      "c2_verified": sum(fd["state"] == "VERIFIED" for fd in findings),
                      "reproduction_mismatches": sum(not c["match"] for fd in findings for c in fd["confirmations"])}
        print("E8c", {k: res["e8c"][k] for k in ("published", "distinct_onchain", "c2_verified",
                                                  "reproduction_mismatches")}, flush=True)
        save()

        # ---------------------------------------------------------------- E8d
        with open(PATCH_MANIFEST) as f:
            patches = {p["function_id"]: p for p in json.load(f)["patches"]}
        e8d = []
        for fd in findings:
            tp = fd["state"] == "VERIFIED" and fd["label"] in (1, 2) and fd["record"]["pred"] == fd["label"]
            if not tp:
                continue
            p = patches[fd["function_id"]]
            rec2 = L.compute_record(model, ident, p["patched_path"], p["start_byte"], p["end_byte"],
                                    fd["function_id"])
            assert rec2["source_sha256"] == p["patched_source_sha256"]
            fid = L.b32(fd["finding_id"])
            row = gw.send(f_.patchFinding(fid, L.b32(rec2["source_sha256"]), L.b32(rec2["record_sha256"]),
                                          rec2["pred"]), "patch_finding", meta={"function_id": fd["function_id"]})
            closures = []
            for i in range(4):
                r = pool.request(i, {"op": "confirm_closure", "finding_id": fd["finding_id"], "checkpoint": ckpt,
                                     "config": LIVE_CFG, "path": p["patched_path"], "start_byte": p["start_byte"],
                                     "end_byte": p["end_byte"], "function_id": fd["function_id"]})
                closures.append({"validator_id": f"validator_{i:02d}", "match": r["match"],
                                 "record_sha256": r["record"]["record_sha256"],
                                 "skipped_state": r["skipped_state"], "tx": r["tx"]})
                if r["tx"]:
                    txlog.append(r["tx"])
            st = reg.finding(fid)
            e8d.append({"function_id": fd["function_id"], "label": fd["label"], "rule": p["rule"],
                        "original_pred": fd["record"]["pred"], "original_probs": fd["record"]["probs"],
                        "patched_pred": rec2["pred"], "patched_probs": rec2["probs"], "reassess_record": rec2,
                        "patch_tx": row, "closures": closures, "state": st["state"]})
            print(f"  {fd['function_id']}: {fd['record']['pred']} -> {rec2['pred']} "
                  f"{rec2['probs']} -> {st['state']}", flush=True)
        res["e8d"] = {"patched": e8d, "closed": sum(x["state"] == "CLOSED" for x in e8d),
                      "eligible_tp": len(e8d),
                      "tp_not_found": sorted(set(patches) - {fd["function_id"] for fd in findings
                                                              if fd["record"]["pred"] == fd["label"]})}
        print("E8d closed", res["e8d"]["closed"], "of", len(e8d), "not detected:", res["e8d"]["tp_not_found"],
              flush=True)
    finally:
        pool.stop()
        save()
        print("saved", os.path.join(OUT, f"e8acd_{stamp}.json"), flush=True)


if __name__ == "__main__":
    main()
