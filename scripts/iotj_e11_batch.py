"""E11: run a list of E11 configs through scripts/iotj_e11_run.py with bounded parallelism (iotj_experiments/PROTOCOL.md §3)."""
from __future__ import annotations
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parent.parent
TS = os.environ["IOTJ_TS_OVERLAY"]

def run(cfg_path: str, threads: int) -> dict:
    cfg = yaml.safe_load(open(cfg_path))
    out = ROOT / cfg["output_root"] / cfg["experiment_name"]
    log = ROOT / "iotj_experiments/logs/e11" / (cfg["experiment_name"] + ".log")
    if (out / "results/run_completion.json").exists():
        return {"config": cfg_path, "status": "skipped_done"}
    if out.exists():
        return {"config": cfg_path, "status": "skipped_partial_output_exists"}
    env = {k: v for k, v in os.environ.items() if k != "PURECHAIN_PRIVATE_KEY"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=f"{TS}:.", OMP_NUM_THREADS=str(threads))
    t0 = time.time()
    with open(log, "w") as fh:
        rc = subprocess.call([str(ROOT / ".venv/bin/python"), "-B", "-W", "ignore",
                              "scripts/iotj_e11_run.py", "--config", cfg_path,
                              "--threads", str(threads)], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
    rec = {"config": cfg_path, "rc": rc, "sec": round(time.time() - t0, 1),
           "completed": (out / "results/run_completion.json").exists()}
    with open(ROOT / "iotj_experiments/logs/e11/batch_log.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(rec, flush=True)
    return rec

def main() -> int:
    jobs, threads = int(sys.argv[1]), int(sys.argv[2])
    cfgs = [l.strip() for l in open(sys.argv[3]) if l.strip()]
    with ThreadPoolExecutor(jobs) as ex:
        res = list(ex.map(lambda c: run(c, threads), cfgs))
    print("DONE", sum(r.get("completed", False) for r in res), "/", len(res))
    return 0

if __name__ == "__main__":
    sys.exit(main())
