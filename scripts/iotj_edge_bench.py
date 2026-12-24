"""E6: per-function detection pipeline and replay cost on gateway-class resources.

Pre-registered in iotj_experiments/PROTOCOL.md section 8. Standalone: needs only this
repository (src/, data/ sources, one run directory) and Python 3.12 with torch,
torch_geometric, numpy, pyyaml, tree_sitter and tree_sitter_solidity. No GPU, no
network, no ledger key.

Per function (batch 1, all from bytes on disk):
  read source -> tree-sitter parse -> FunctionGATv3 graph (src/graph_v3.py)
  -> check model-input hash against the manifest -> inference inside
  model_binding.bound_inference (state identity checked on entry and exit)
  -> prediction record citing the model digest -> SHA-256 of the record.
Also: model load time (load_run_checkpoint_v3: sidecar, file hash, architecture
identity, state digests), replay of one recorded FedAvg round with the unmodified
Validator, and peak RSS.

  # build the fixed sample once (host)
  python scripts/iotj_edge_bench.py sample --out iotj_experiments/e6/sample.json
  # run (host, container or device)
  python scripts/iotj_edge_bench.py run --sample iotj_experiments/e6/sample.json \
      --run-dir iotj_experiments/runs/cv/iotj_cv_f0_s20261124_fedavg --replay-round 5 \
      --label pi4 --out iotj_experiments/results/e6/pi4.json

On a Raspberry Pi 4/5 or Jetson (aarch64): install Python 3.12, then
`pip install torch --index-url https://download.pytorch.org/whl/cpu`,
`pip install torch_geometric numpy pyyaml tree_sitter==<same> tree_sitter_solidity==<same>`
(versions as recorded in the output's "environment" field of the emulation runs),
copy the repository subset (src/, scripts/iotj_edge_bench.py, the sample's source
files, the run directory), and run the "run" command with --threads set to the
core count. Report the device model and OS with --label.

E9 additions (iotj_experiments/e9/PROTOCOL_E9.md); both default to the E6 behaviour:
  --records-out PATH  also write the per-function prediction records (for comparison
                      across architectures; E6 stored only their joint hash).
  --device cuda       run the model and graph on the GPU (Jetson exploratory arm). The
                      identity checks still hash the state on the CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import resource
import statistics
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

SAMPLE_SEED = 20261208
SAMPLE_N = 200


def canonical(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":")).encode()


def make_sample(out: str, fold: int = 0) -> None:
    with open(os.path.join(REPO, f"iotj_experiments/splits/cv5_fold{fold}/test.json")) as f:
        test = json.load(f)
    with open(os.path.join(REPO, "data/function_graphs_v3/functions.json")) as f:
        fns = {x["function_id"]: x for x in json.load(f)}
    ids = sorted(e["function_id"] for e in test["entries"])
    rng = random.Random(SAMPLE_SEED)
    pick = sorted(rng.sample(ids, min(SAMPLE_N, len(ids))))
    rows = [{"function_id": i, "path": fns[i]["path"], "start_byte": int(fns[i]["start_byte"]),
             "end_byte": int(fns[i]["end_byte"]),
             "model_input_sha256": fns[i]["model_input_sha256"],
             "source_sha256": fns[i]["source_sha256"]} for i in pick]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"fold": fold, "seed": SAMPLE_SEED, "manifest_sha256": test["manifest_sha256"],
                   "n": len(rows), "functions": rows}, f, indent=1)
    print("wrote", out, len(rows))


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summary(xs):
    return {"n": len(xs), "median_ms": 1e3 * statistics.median(xs), "p95_ms": 1e3 * pct(xs, 0.95),
            "mean_ms": 1e3 * statistics.fmean(xs), "max_ms": 1e3 * max(xs)}


def cgroup_limits() -> dict:
    lim = {}
    for name, path in (("cpu_max", "/sys/fs/cgroup/cpu.max"), ("memory_max", "/sys/fs/cgroup/memory.max")):
        try:
            with open(path) as f:
                lim[name] = f.read().strip()
        except OSError:
            lim[name] = None
    return lim


def run(a) -> None:
    t_import = time.perf_counter()
    import torch
    import yaml
    from torch_geometric.data import Batch
    from src import graph_v3 as G
    from src import model_binding as mb
    from src.fgat_v3_federated import load_run_checkpoint_v3
    from src.model import build_model_from_config
    from src.model_dispatch import graph_forward
    import_sec = time.perf_counter() - t_import
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")

    with open(a.sample) as f:
        sample = json.load(f)
    run_dir = a.run_dir
    with open(os.path.join(run_dir, "config_used.yaml")) as f:
        cfg = yaml.safe_load(f)

    # ---- model load (provenance-checked) ---------------------------------
    t0 = time.perf_counter()
    model, side = load_run_checkpoint_v3(
        os.path.join(run_dir, "results/artifacts/global_model_final_stage.pt"),
        lambda: build_model_from_config(cfg))
    identity = mb.ActiveModelIdentity(
        state_digest=side["model_state_sha256"], raw_state_sha256=side["model_state_raw_sha256"],
        origin=side["model_origin"], accepted_round=side["model_accepted_round"])
    mb.check_model_identity(model, identity)
    model.to(dev)
    mb.check_model_identity(model, identity)
    model.eval()
    load_sec = time.perf_counter() - t0
    rss_after_load = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # ---- per-function pipeline -------------------------------------------
    stages = {k: [] for k in ("read", "parse", "graph", "infer_bound", "record", "total")}
    records, mismatches = [], 0
    for rep in range(a.repeats):
        for fn in sample["functions"]:
            ts = time.perf_counter()
            with open(os.path.join(REPO, fn["path"]), "rb") as f:
                raw = f.read()
            t1 = time.perf_counter()
            ctx = G.FileContext(raw)
            node = next(n for n in G.function_nodes(ctx.tree.root_node)
                        if (n.start_byte, n.end_byte) == (fn["start_byte"], fn["end_byte"]))
            t2 = time.perf_counter()
            data = G.to_data(G.build_function(ctx, node))
            mih = G.model_input_hash(data)
            if mih != fn["model_input_sha256"]:
                mismatches += 1
            batch = Batch.from_data_list([data]).to(dev)
            t3 = time.perf_counter()
            with mb.bound_inference(model, identity):
                logits, _ = graph_forward(model, batch)
                probs = torch.softmax(logits[0], 0).cpu()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t4 = time.perf_counter()
            rec = {"function_id": fn["function_id"],
                   "source_sha256": hashlib.sha256(raw).hexdigest(),
                   "model_input_sha256": mih, "model_state_sha256": identity.state_digest,
                   "pred": int(torch.argmax(probs)), "probs": [round(float(p), 6) for p in probs]}
            rec["record_sha256"] = hashlib.sha256(canonical(rec)).hexdigest()
            t5 = time.perf_counter()
            if rep == a.repeats - 1:
                records.append(rec)
            for k, v in (("read", t1 - ts), ("parse", t2 - t1), ("graph", t3 - t2),
                         ("infer_bound", t4 - t3), ("record", t5 - t4), ("total", t5 - ts)):
                stages[k].append(v)
    wall = sum(stages["total"])

    # ---- replay of one recorded FedAvg round ------------------------------
    replay = None
    if a.replay_round:
        from src.validator import Validator
        from src.evidence_policy import V3_EVIDENCE_POLICY
        from src.mock_chain import MockPureChain, UpdateEntry, GlobalEntry
        with open(os.path.join(run_dir, "results/chain_ledger.json")) as f:
            led = json.load(f)
        times, verdicts = [], []
        with tempfile.TemporaryDirectory() as td:
            for _ in range(a.replay_repeats):
                chain = MockPureChain(os.path.join(td, "view.json"), 4, 3)
                chain.ledger.updates = [UpdateEntry(**u) for u in led["updates"]]
                chain.ledger.globals_ = [GlobalEntry(**g) for g in led["globals"]]
                v = Validator("edge_validator", os.path.join(run_dir, "results/artifacts"),
                              require_metadata=True, evidence_policy=V3_EVIDENCE_POLICY)
                t0 = time.perf_counter()
                verdict = v.verify_round(a.replay_round, chain)
                times.append(time.perf_counter() - t0)
                verdicts.append(f"{verdict.verdict}:{verdict.reason}")
        replay = {"round": a.replay_round, **summary(times), "verdicts": sorted(set(verdicts))}

    out = {
        "label": a.label, "threads": a.threads, "repeats": a.repeats, "device": a.device,
        "limits": cgroup_limits(), "cpu_count_visible": os.cpu_count(),
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "platform": platform.platform(), "torch": torch.__version__,
                        "processor": platform.processor(),
                        "cuda": (torch.cuda.get_device_name(0) if dev.type == "cuda" else None)},
        "run_dir": run_dir, "model_state_sha256": identity.state_digest,
        "sample_n": len(sample["functions"]), "model_input_hash_mismatches": mismatches,
        "import_sec": import_sec, "model_load_sec": load_sec,
        "per_function": {k: summary(v) for k, v in stages.items()},
        "throughput_fn_per_sec": len(stages["total"]) / wall,
        "replay": replay,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "rss_after_load_mb": rss_after_load / 1024,
        "records_sha256": hashlib.sha256(canonical(records)).hexdigest(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    if a.records_out:
        with open(a.records_out, "w") as f:
            json.dump(records, f, indent=1)
    print(json.dumps({"label": a.label, "median_ms": out["per_function"]["total"]["median_ms"],
                      "p95_ms": out["per_function"]["total"]["p95_ms"],
                      "thr": out["throughput_fn_per_sec"], "rss": out["peak_rss_mb"],
                      "load_s": load_sec, "replay": replay and replay["median_ms"],
                      "mismatch": mismatches}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out", required=True)
    s.add_argument("--fold", type=int, default=0)
    r = sub.add_parser("run")
    r.add_argument("--sample", required=True)
    r.add_argument("--run-dir", required=True)
    r.add_argument("--replay-round", type=int, default=5)
    r.add_argument("--replay-repeats", type=int, default=5)
    r.add_argument("--repeats", type=int, default=1)
    r.add_argument("--threads", type=int, default=1)
    r.add_argument("--label", default="host")
    r.add_argument("--out", required=True)
    r.add_argument("--records-out", default=None)
    r.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = ap.parse_args()
    if a.cmd == "sample":
        make_sample(a.out, a.fold)
    else:
        run(a)


if __name__ == "__main__":
    main()
