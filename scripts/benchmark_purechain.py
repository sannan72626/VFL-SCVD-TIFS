"""PureChain on-chain overhead benchmark.

Measures real transaction latency on the PureChain testnet by:
  1. Parsing chain_commit_sec from the most recent purechain_run experiment.
  2. Sending a fresh probe burst (submitUpdate × N) and timing each confirmation.

The results are saved to outputs/purechain_benchmark.json and go into the
blockchain-overhead table in the paper.

Note: PureChain testnet's eth_call / eth_getCode RPC endpoints do not expose
EVM state (they return 0 bytes), so the purechainlib built-in benchmarks
(measureLatency, testTPS, benchmarkThroughput) — which rely on eth_call — are
not used here.  Write transactions (execute) work correctly, and we measure
those directly.

Usage:
    python scripts/benchmark_purechain.py --config configs/config.yaml
    python scripts/benchmark_purechain.py --config configs/config.yaml --force-redeploy
    python scripts/benchmark_purechain.py --config configs/config.yaml --probe-n 10

Private keys are read from PURECHAIN_PRIVATE_KEY env var and never logged.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time

import yaml


def _load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _pretty(d: object) -> None:
    print(json.dumps(d, indent=2, default=str))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PureChain on-chain overhead benchmark")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument(
        "--force-redeploy",
        action="store_true",
        help="Deploy fresh contracts even if a registry file already exists.",
    )
    p.add_argument(
        "--probe-n",
        type=int,
        default=5,
        help="Number of fresh probe transactions to send for latency measurement.",
    )
    return p.parse_args()


def _fl_chain_metrics(results_dir: str) -> dict | None:
    """Parse chain_commit_sec from the most recent purechain_run round_metrics.csv."""
    pattern = os.path.join(results_dir, "purechain_run", "results", "round_metrics.csv")
    candidates = glob.glob(pattern)
    if not candidates:
        return None
    path = sorted(candidates)[-1]
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        return None

    chain_secs = [float(r["chain_commit_sec"]) for r in rows]
    txns_per_round = 10  # 5 submit_update + 1 submit_global + 4 submit_verdict
    per_tx = [s / txns_per_round for s in chain_secs]

    return {
        "source": path,
        "rounds": len(rows),
        "txns_per_round": txns_per_round,
        "chain_commit_sec_per_round": {
            "values": chain_secs,
            "min": round(min(chain_secs), 3),
            "max": round(max(chain_secs), 3),
            "mean": round(sum(chain_secs) / len(chain_secs), 3),
        },
        "latency_per_tx_sec": {
            "values": per_tx,
            "min": round(min(per_tx), 3),
            "max": round(max(per_tx), 3),
            "mean": round(sum(per_tx) / len(per_tx), 3),
        },
        "tps_per_round": {
            "values": [round(txns_per_round / s, 4) for s in chain_secs],
            "mean": round(txns_per_round / (sum(chain_secs) / len(chain_secs)), 4),
        },
        "rounds_finalized": sum(1 for r in rows if r.get("finalized", "").lower() == "true"),
    }


def _probe_burst(chain, probe_n: int) -> dict:
    """Send probe_n submitUpdate transactions and measure per-tx confirmation latency."""
    latencies = []
    probe_round = 9999
    print(f"[bench] Sending {probe_n} probe submitUpdate transactions …")
    for i in range(probe_n):
        client_id = f"probe_{i:02d}"
        dummy_hash = "ab" * 32
        t0 = time.perf_counter()
        chain.submit_update(probe_round, client_id, dummy_hash)
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)
        print(f"  probe {i+1}/{probe_n}  latency={elapsed*1000:.1f}ms")

    return {
        "probe_n": probe_n,
        "latencies_sec": [round(x, 4) for x in latencies],
        "min_ms": round(min(latencies) * 1000, 1),
        "max_ms": round(max(latencies) * 1000, 1),
        "mean_ms": round(sum(latencies) / len(latencies) * 1000, 1),
    }


def main() -> None:
    args = parse_args()
    cfg = _load_cfg(args.config)
    cfg.setdefault("blockchain", {})["private_key"] = os.environ.get(
        "PURECHAIN_PRIVATE_KEY",
        cfg.get("blockchain", {}).get("private_key", ""),
    )
    bc = cfg.get("blockchain", {})

    backend = bc.get("backend", "mock")
    if backend != "purechain":
        print(
            "ERROR: config.yaml has backend: mock — set 'backend: purechain' and "
            "fill in 'private_key' before running this benchmark.",
            file=sys.stderr,
        )
        sys.exit(1)

    network = bc.get("network", "testnet")
    private_key = bc.get("private_key", "")
    if not private_key:
        print(
            "ERROR: private_key is empty in config.yaml blockchain section.\n"
            "Set PURECHAIN_PRIVATE_KEY env var to your testnet private key and retry.",
            file=sys.stderr,
        )
        sys.exit(1)

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.purechain_adapter import PureChainAdapter

    chain = PureChainAdapter(
        network=network,
        private_key=private_key,
        quorum=bc.get("quorum", 3),
    )
    chain.deploy(force_redeploy=args.force_redeploy)

    network_info = chain.pc.network()
    print(f"\n[bench] Connected to {network}")
    print(f"[bench] Network info: {network_info}\n")

    # ---- 1. FL-derived chain metrics -----------------------------------------
    results_dir = cfg.get("outputs", {}).get("results_dir", "outputs/results")
    # purechain_run output goes one level up from results_dir
    outputs_dir = os.path.dirname(results_dir)
    fl_metrics = _fl_chain_metrics(outputs_dir)
    if fl_metrics:
        print("[bench] FL-derived chain metrics:")
        print(f"  Rounds: {fl_metrics['rounds']}  |  "
              f"Avg chain time/round: {fl_metrics['chain_commit_sec_per_round']['mean']:.3f}s  |  "
              f"Avg latency/tx: {fl_metrics['latency_per_tx_sec']['mean']*1000:.1f}ms  |  "
              f"Avg TPS: {fl_metrics['tps_per_round']['mean']:.3f}")
    else:
        print("[bench] No purechain_run round_metrics found — skipping FL-derived metrics.")

    # ---- 2. Fresh probe burst ------------------------------------------------
    probe_results = _probe_burst(chain, args.probe_n)
    print(f"\n[bench] Probe burst summary:")
    print(f"  min={probe_results['min_ms']}ms  "
          f"max={probe_results['max_ms']}ms  "
          f"mean={probe_results['mean_ms']}ms")

    # ---- Save results --------------------------------------------------------
    results = {
        "network": network,
        "network_info": network_info,
        "fl_derived_chain_metrics": fl_metrics,
        "probe_burst": probe_results,
    }

    out_path = os.path.join("outputs", "purechain_benchmark.json")
    os.makedirs("outputs", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n[bench] Results saved to {out_path}")
    _pretty(results)


if __name__ == "__main__":
    main()
