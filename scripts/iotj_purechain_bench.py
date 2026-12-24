"""E7: live PureChain benchmark of the provenance records (PROTOCOL.md section 9).

Runs under system python3 (purechainlib, web3, solcx). Three subcommands:

  plan     build the commit sequence of one recorded FedAvg run (5 rounds x
           [3 update hashes, 1 global record, 4 verdicts]) plus 10 prediction-record
           digests from the run's test predictions. Pure JSON, no network.
  dry-run  replay the plan against MockPureChain and ABI-encode every call offline
           with the same contracts and compiler settings as purechainlib (solc 0.8.20, optimizer 200, evm berlin); no network, no key.
  live     deploy fresh contracts on the PureChain testnet and send the plan
           sequentially, one confirmed transaction at a time. The private key is
           read from PURECHAIN_PRIVATE_KEY only; it is never printed, logged or
           written, and is scrubbed from any error text before it is stored.

Contract addresses go to iotj_experiments/purechain/deployed_contracts.json
(never outputs/deployed_contracts.json).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

SOLC = "0.8.20"   # purechainlib default; compiled as purechainlib does (optimizer 200, evm berlin)
REGISTRY = os.path.join(REPO, "iotj_experiments/purechain/deployed_contracts.json")


def canonical(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":")).encode()


# ------------------------------------------------------------------ plan
def build_plan(run_dir: str, predictions: str, out: str) -> None:
    with open(os.path.join(run_dir, "results/chain_ledger.json")) as f:
        led = json.load(f)
    txs = []
    for r in sorted({g["round"] for g in led["globals"]}):
        for u in [u for u in led["updates"] if u["round"] == r]:
            txs.append({"type": "update", "round": r, "args": [r, u["client_id"], u["update_hash"]]})
        g = next(g for g in led["globals"] if g["round"] == r)
        meta = json.dumps({"aggregation_rule": g["aggregation_rule"], "weights": g["weights"],
                           "client_update_hashes": g["client_update_hashes"],
                           "evidence_hash": g.get("evidence_hash", "")}, sort_keys=True)
        txs.append({"type": "global", "round": r, "args": [r, g["global_model_hash"], meta]})
        for v in [v for v in led["verdicts"] if v["round"] == r]:
            txs.append({"type": "verdict", "round": r,
                        "args": [r, v["validator_id"], 1 if v["verdict"] == "OK" else 2,
                                 v["recomputed_hash"], v["reported_hash"]]})
    # Prediction records: positives predicted first, then the rest, by function_id.
    with open(predictions) as f:
        lines = [json.loads(x) for x in f]
    meta = lines[0]["_meta"]
    rows = lines[1:]
    with open(os.path.join(REPO, "data/function_graphs_v3/functions.json")) as f:
        src = {x["function_id"]: x["source_sha256"] for x in json.load(f)}
    rows.sort(key=lambda x: (x["pred"] == 0, x["function_id"]))
    final_round = max(g["round"] for g in led["globals"])
    for x in rows[:10]:
        rec = {"function_id": x["function_id"], "source_sha256": src[x["function_id"]],
               "model_state_sha256": meta["model_state_sha256"], "pred": x["pred"],
               "probs": x["probs"]}
        digest = hashlib.sha256(canonical(rec)).hexdigest()
        txs.append({"type": "prediction", "round": final_round, "record": rec,
                    "args": [src[x["function_id"]], x["pred"], digest, final_round,
                             int(round(100 * max(x["probs"])))]})
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"run_dir": run_dir, "predictions": predictions,
                   "model_state_sha256": meta["model_state_sha256"],
                   "n": len(txs), "transactions": txs}, f, indent=1)
    from collections import Counter
    print("plan", out, Counter(t["type"] for t in txs))


# ------------------------------------------------------------------ contracts
METHOD = {"update": ("update_registry", "submitUpdate"),
          "global": ("model_registry", "submitGlobal"),
          "verdict": ("verification_log", "submitVerdict"),
          "prediction": ("vuln_lifecycle", "reportVuln")}


def call_args(t):
    a = t["args"]
    b32 = lambda h: bytes.fromhex(h) if h else b"\x00" * 32  # noqa: E731
    if t["type"] == "update":
        return [a[0], a[1], b32(a[2])]
    if t["type"] == "global":
        return [a[0], b32(a[1]), a[2]]
    if t["type"] == "verdict":
        return [a[0], a[1], a[2], b32(a[3]), b32(a[4])]
    return [b32(a[0]), a[1], b32(a[2]), a[3], a[4]]


def new_slots(t) -> int:
    """Non-zero 32-byte storage slots created per record (analytic, from the contract
    layouts in src/contracts.py; array-length slots are not counted)."""
    if t["type"] == "update":
        return 1                                        # mapping -> bytes32
    if t["type"] == "global":
        n = len(t["args"][2].encode())                  # GlobalRecord{bytes32,string,bool}
        return 1 + 1 + (math.ceil(n / 32) if n > 31 else 0) + 1
    if t["type"] == "verdict":                          # VerdictRecord{string<32B,uint8,bytes32,bytes32}
        return 1 + 1 + bool(t["args"][3]) + bool(t["args"][4])
    # VulnEntry: non-zero slots at report time are contractHash, vulnClass (if > 0),
    # evidenceHash, round, {confidence,state} (packed), reportedAt; plus the entryIds element.
    return 5 + (t["args"][1] > 0) + 1


def compile_all():
    import solcx
    from src.contracts import (MODEL_REGISTRY_SOL, UPDATE_REGISTRY_SOL,
                               VERIFICATION_LOG_SOL, VULN_LIFECYCLE_SOL)
    solcx.set_solc_version(SOLC)
    abis = {}
    for name, srcs in (("update_registry", UPDATE_REGISTRY_SOL), ("model_registry", MODEL_REGISTRY_SOL),
                       ("verification_log", VERIFICATION_LOG_SOL), ("vuln_lifecycle", VULN_LIFECYCLE_SOL)):
        out = solcx.compile_source(srcs, output_values=["abi", "bin"], solc_version=SOLC,
                                   optimize=True, optimize_runs=200, evm_version="berlin")
        (_, c), = out.items()
        abis[name] = c
    return abis


def calldata_len(abis, t) -> int:
    from web3 import Web3
    name, method = METHOD[t["type"]]
    c = Web3().eth.contract(abi=abis[name]["abi"])
    data = c.functions[method](*call_args(t))._encode_transaction_data()
    return (len(data) - 2) // 2


def stats(xs):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * 0.95
    p95 = xs[int(k)] + (xs[min(int(k) + 1, len(xs) - 1)] - xs[int(k)]) * (k - int(k))
    return {"n": len(xs), "median": statistics.median(xs), "p95": p95, "min": xs[0], "max": xs[-1],
            "mean": statistics.fmean(xs)}


# ------------------------------------------------------------------ dry run
def dry_run(plan_path: str, out: str) -> None:
    import tempfile
    from src.mock_chain import MockPureChain
    with open(plan_path) as f:
        plan = json.load(f)
    abis = compile_all()
    rows = []
    with tempfile.TemporaryDirectory() as td:
        chain = MockPureChain(os.path.join(td, "ledger.json"), 4, 3)
        lifecycle = []
        for i, t in enumerate(plan["transactions"]):
            a = t["args"]
            t0 = time.perf_counter()
            if t["type"] == "update":
                chain.submit_update(a[0], a[1], a[2])
            elif t["type"] == "global":
                m = json.loads(a[2])
                chain.submit_global(a[0], a[1], m["aggregation_rule"], m["weights"],
                                    m["client_update_hashes"], m["evidence_hash"])
            elif t["type"] == "verdict":
                chain.submit_verdict(a[0], a[1], "OK" if a[2] == 1 else "REJECT", a[3], a[4])
            else:
                lifecycle.append(a)
            sec = time.perf_counter() - t0
            if t["type"] == "verdict" and sum(1 for x in plan["transactions"][i + 1:]
                                             if x["type"] == "verdict" and x["round"] == t["round"]) == 0:
                o = chain.finalize_round(t["round"])
                assert o.finalized, f"round {t['round']} did not finalize in dry run"
            rows.append({"i": i, "type": t["type"], "round": t["round"], "latency_sec": sec,
                         "calldata_bytes": calldata_len(abis, t), "new_storage_slots": new_slots(t)})
    res = summarise(rows, "mock")
    res["finalized_rounds"] = len(chain.ledger.outcomes)
    write(out, plan, rows, res)


def summarise(rows, backend):
    by = {}
    for typ in ("update", "global", "verdict", "prediction"):
        rr = [r for r in rows if r["type"] == typ and r.get("status", 1) == 1]
        by[typ] = {"latency_sec": stats([r["latency_sec"] for r in rr]),
                   "gas_used": stats([r["gas_used"] for r in rr if r.get("gas_used") is not None]),
                   "calldata_bytes": stats([r["calldata_bytes"] for r in rr]),
                   "new_storage_bytes": stats([32 * r["new_storage_slots"] for r in rr])}
    ok = [r for r in rows if r.get("status", 1) == 1]
    wall = sum(r["latency_sec"] for r in rows)
    return {"backend": backend, "n_tx": len(rows), "n_ok": len(ok),
            "n_failed": len(rows) - len(ok), "retries": sum(r.get("retries", 0) for r in rows),
            "sequential_throughput_tx_per_sec": len(ok) / wall if wall else None,
            "total_sec": wall, "by_type": by}


def write(out, plan, rows, res):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"plan_sha256": hashlib.sha256(canonical(plan)).hexdigest(),
                   "run_dir": plan["run_dir"], "summary": res, "transactions": rows}, f, indent=1)
    print(json.dumps({k: res[k] for k in ("backend", "n_tx", "n_ok", "n_failed", "retries",
                                          "sequential_throughput_tx_per_sec", "total_sec")}))
    for typ, v in res["by_type"].items():
        if v["latency_sec"]:
            print(typ, "median_s=%.4f p95_s=%.4f" % (v["latency_sec"]["median"], v["latency_sec"]["p95"]),
                  "gas=%s" % (v["gas_used"] and v["gas_used"]["median"]),
                  "calldata=%s" % v["calldata_bytes"]["median"])


# ------------------------------------------------------------------ live
def live(plan_path: str, out: str, max_retries: int = 2) -> None:
    key = os.environ.get("PURECHAIN_PRIVATE_KEY", "")
    if not key.strip():
        sys.exit("PURECHAIN_PRIVATE_KEY is not set")

    def scrub(s: str) -> str:
        k = key.strip()
        for v in {k, k.removeprefix("0x"), "0x" + k.removeprefix("0x")}:
            if v:
                s = s.replace(v, "<redacted>")
        return s[:500]

    with open(plan_path) as f:
        plan = json.load(f)
    abis = compile_all()
    import solcx
    import purechainlib.compiler as pcc
    from src.purechain_adapter import PureChainAdapter
    solcx.set_solc_version(SOLC)
    pcc.SolidityCompiler.__init__.__defaults__ = (SOLC,)

    ad = PureChainAdapter(network="testnet", private_key=key, quorum=3,
                          contract_registry_path=REGISTRY)
    del key  # the adapter's signer holds it; nothing else here does
    w3 = ad.pc.web3
    net = {"chain_id": w3.eth.chain_id, "rpc": ad.pc.network_config["rpc"],
           "start_block": w3.eth.block_number,
           "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "signer": ad.pc.signer.address, "solc": SOLC}
    print("network", json.dumps(net))

    # ---- deploy fresh contracts ------------------------------------------
    from src.contracts import (MODEL_REGISTRY_SOL, UPDATE_REGISTRY_SOL,
                               VERIFICATION_LOG_SOL, VULN_LIFECYCLE_SOL)
    deploys = {}
    for name, srcs in (("update_registry", UPDATE_REGISTRY_SOL), ("model_registry", MODEL_REGISTRY_SOL),
                       ("verification_log", VERIFICATION_LOG_SOL), ("vuln_lifecycle", VULN_LIFECYCLE_SOL)):
        t0 = time.perf_counter()

        async def _dep(s=srcs):
            fac = await ad.pc.contract(s)
            return await fac.deploy()
        c = ad._loop.run_until_complete(_dep())
        deploys[name] = {"address": c.address, "latency_sec": time.perf_counter() - t0,
                         "bytecode_bytes": len(abis[name]["bin"]) // 2}
        ad.contracts[name] = c
        print("deployed", name, c.address, "%.2fs" % deploys[name]["latency_sec"], flush=True)
    os.makedirs(os.path.dirname(REGISTRY), exist_ok=True)
    with open(REGISTRY, "w") as f:
        json.dump({k: v["address"] for k, v in deploys.items()}, f, indent=2)

    # ---- sequential sends --------------------------------------------------
    rows = []
    for i, t in enumerate(plan["transactions"]):
        name, method = METHOD[t["type"]]
        row = {"i": i, "type": t["type"], "round": t["round"],
               "calldata_bytes": calldata_len(abis, t), "new_storage_slots": new_slots(t),
               "retries": 0, "errors": []}
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                rcpt = ad._loop.run_until_complete(
                    ad.pc.execute(ad.contracts[name], method, *call_args(t)))
                row.update(latency_sec=time.perf_counter() - t0, status=int(rcpt["status"]),
                           gas_used=int(rcpt["gasUsed"]), block=int(rcpt["blockNumber"]),
                           tx_hash=rcpt["transactionHash"].hex()
                           if hasattr(rcpt["transactionHash"], "hex") else str(rcpt["transactionHash"]),
                           effective_gas_price=int(rcpt.get("effectiveGasPrice", 0) or 0))
                break
            except Exception as e:  # noqa: BLE001
                row["errors"].append(scrub(f"{type(e).__name__}: {e}"))
                row["retries"] = attempt + 1
                row.update(latency_sec=time.perf_counter() - t0, status=0)
                time.sleep(2)
        rows.append(row)
        print(i, t["type"], "r%d" % t["round"], "status=%s" % row["status"],
              "%.3fs" % row["latency_sec"], "gas=%s" % row.get("gas_used"), flush=True)

    # ---- read back -----------------------------------------------------------
    rb = {}
    try:
        last = max(x["round"] for x in plan["transactions"] if x["type"] == "global")
        g = next(x for x in plan["transactions"] if x["type"] == "global" and x["round"] == last)
        t0 = time.perf_counter()
        h, m = ad.contracts["model_registry"].functions.getGlobal(last).call() \
            if hasattr(ad.contracts["model_registry"], "functions") else (None, None)
        rb = {"round": last, "latency_sec": time.perf_counter() - t0,
              "global_hash_matches": (h.hex() if h is not None else None) in
              (g["args"][1], "0x" + g["args"][1]),
              "metadata_matches": m == g["args"][2]}
    except Exception as e:  # noqa: BLE001
        rb = {"error": scrub(f"{type(e).__name__}: {e}")}

    res = summarise(rows, "purechain_testnet")
    res.update(network={**net, "end_block": w3.eth.block_number,
                        "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
               deploys=deploys, read_back=rb)
    write(out, plan, rows, res)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--out", required=True)
    d = sub.add_parser("dry-run")
    d.add_argument("--plan", required=True)
    d.add_argument("--out", required=True)
    lv = sub.add_parser("live")
    lv.add_argument("--plan", required=True)
    lv.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "plan":
        build_plan(a.run_dir, a.predictions, a.out)
    elif a.cmd == "dry-run":
        dry_run(a.plan, a.out)
    else:
        live(a.plan, a.out)


if __name__ == "__main__":
    main()
