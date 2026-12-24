"""E9: compare device runs with the x86 reference (PROTOCOL_E9.md section 6).

Standard library only, so it also runs on the device for an immediate check:
  python3 scripts/iotj_e9_compare.py results_e9/pi5_8gb [results_e9/jetson_...] \
      [--reference iotj_experiments/e9/reference/x86_host_cpu_t1_records.json] \
      [--e6 iotj_experiments/results/e6] [--out summary.json]

Pre-registered outcomes per run:
  O1 model-input hash mismatches == 0
  O2 predicted class equal to the reference for every function, and
     max |p_device - p_ref| <= 1e-4 (record-hash identity is reported, not required)
  O3 replay verdict OK:hash_match
  O4 latency, throughput, model load, peak RSS, replay time (descriptive)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

TOL = 1e-4


def load(p):
    with open(p) as f:
        return json.load(f)


def compare_records(dev, ref):
    r = {x["function_id"]: x for x in ref}
    same_pred = same_rec = 0
    max_dp = 0.0
    diff_pred = []
    for x in dev:
        y = r.get(x["function_id"])
        if y is None:
            diff_pred.append((x["function_id"], "missing in reference"))
            continue
        if x["pred"] == y["pred"]:
            same_pred += 1
        else:
            diff_pred.append((x["function_id"], f"{y['pred']}->{x['pred']}"))
        same_rec += x["record_sha256"] == y["record_sha256"]
        max_dp = max(max_dp, max(abs(a - b) for a, b in zip(x["probs"], y["probs"])))
    return {"n": len(dev), "n_ref": len(ref), "same_pred": same_pred, "same_record_sha256": same_rec,
            "max_abs_dprob": max_dp, "pred_differences": diff_pred}


def thermal_flags(run_dir, arm):
    """Raspberry Pi: any non-zero get_throttled value seen in the 1 s log."""
    p = os.path.join(run_dir, f"vcgencmd_{arm}.log")
    if not os.path.exists(p):
        return None
    vals = set(re.findall(r"throttled=(0x[0-9a-fA-F]+)", open(p).read()))
    return sorted(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--reference", default=os.path.join(
        here, "iotj_experiments/e9/reference/x86_host_cpu_t1_records.json"))
    ap.add_argument("--e6", default=os.path.join(here, "iotj_experiments/results/e6"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ref = load(a.reference)

    rows, summary = [], {"reference": a.reference, "tolerance": TOL, "runs": []}
    for d in a.run_dirs:
        for f in sorted(glob.glob(os.path.join(d, "*_t*.json"))):
            if f.endswith("_records.json"):
                continue
            res = load(f)
            recf = f[:-5] + "_records.json"
            cmp_ = compare_records(load(recf), ref) if os.path.exists(recf) else None
            arm = os.path.basename(f).split("_")[0]
            rep = res.get("replay") or {}
            o1 = res["model_input_hash_mismatches"] == 0
            o2 = bool(cmp_) and cmp_["same_pred"] == cmp_["n_ref"] == cmp_["n"] and cmp_["max_abs_dprob"] <= TOL
            o3 = rep.get("verdicts") == ["OK:hash_match"]
            pf = res["per_function"]
            run = {"file": f, "label": res["label"], "device": res.get("device", "cpu"),
                   "threads": res["threads"], "machine": res["environment"]["machine"],
                   "torch": res["environment"]["torch"], "python": res["environment"]["python"],
                   "O1_no_input_mismatch": o1, "O2_predictions_match": o2, "O3_replay_ok": o3,
                   "records": cmp_, "median_ms": pf["total"]["median_ms"], "p95_ms": pf["total"]["p95_ms"],
                   "infer_bound_median_ms": pf["infer_bound"]["median_ms"],
                   "throughput_fn_per_sec": res["throughput_fn_per_sec"],
                   "model_load_sec": res["model_load_sec"], "peak_rss_mb": res["peak_rss_mb"],
                   "replay_median_ms": rep.get("median_ms"), "replay_verdicts": rep.get("verdicts"),
                   "throttled_values": thermal_flags(d, arm)}
            summary["runs"].append(run)
            rows.append(run)

    e6 = {}
    for f in sorted(glob.glob(os.path.join(a.e6, "docker_cpus*_mem2g.json"))):
        r = load(f)
        e6[r["threads"]] = r["per_function"]["total"]["median_ms"]

    print(f"reference: {a.reference}\n")
    print("| run | dev | thr | O1 | O2 (pred same / max dp) | O3 | median ms | p95 ms | bound inf ms | fn/s | load s | RSS MB | replay ms | E6 docker median ms |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        c = r["records"] or {}
        e6s = "%.1f" % e6[r["threads"]] if r["threads"] in e6 else "–"
        o2s = f"{'PASS' if r['O2_predictions_match'] else 'FAIL'} ({c.get('same_pred')}/{c.get('n_ref')} / {c.get('max_abs_dprob', float('nan')):.1e})"
        print(f"| {r['label']} | {r['device']} | {r['threads']} | {'PASS' if r['O1_no_input_mismatch'] else 'FAIL'} | {o2s} | "
              f"{'PASS' if r['O3_replay_ok'] else 'FAIL ' + str(r['replay_verdicts'])} | {r['median_ms']:.1f} | {r['p95_ms']:.1f} | "
              f"{r['infer_bound_median_ms']:.1f} | {r['throughput_fn_per_sec']:.1f} | {r['model_load_sec']:.2f} | "
              f"{r['peak_rss_mb']:.0f} | {r['replay_median_ms'] if r['replay_median_ms'] is None else round(r['replay_median_ms'], 1)} | "
              f"{e6s} |")
    for r in rows:
        c = r["records"] or {}
        if c.get("pred_differences"):
            print(f"\n{r['label']}: prediction differences {c['pred_differences']}")
        if r["throttled_values"] and r["throttled_values"] != ["0x0"]:
            print(f"\n{r['label']}: Raspberry Pi throttling flags seen: {r['throttled_values']} (PROTOCOL_E9 section 5.4)")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(summary, f, indent=1)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
