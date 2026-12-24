"""E10 analysis: N1 (all scenario-rounds as expected), N2 (honest replays OK on every host),
N3 (descriptive per-host costs). Reads only iotj_experiments/results/e10/{sequential,concurrent}."""
import json, statistics as st, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("iotj_experiments/results/e10")

def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]

def med(xs): return st.median(xs) if xs else None
def p95(xs):
    xs = sorted(xs); return xs[min(len(xs)-1, int(round(0.95*(len(xs)-1))))] if xs else None

out = {}
for mode in ("sequential", "concurrent"):
    d = ROOT / mode
    s = json.load(open(d / "summary.json"))
    rows = s["rows"]
    tr = jl(d / "transfer.jsonl")
    link = jl(d / "link.jsonl")
    n1 = {"rows": len(rows), "as_expected": sum(r["as_expected"] for r in rows),
          "scenarios": len({r["scenario"] for r in rows})}
    hon = [t for t in tr if t["scenario"] == "honest"]
    n2_by = defaultdict(lambda: [0, 0])
    for t in hon:
        n2_by[t["label"]][1] += 1
        n2_by[t["label"]][0] += (t["verdict"] == "OK" and t["honest_reason"] == "hash_match")
    # honest-mode validators in every scenario: does their honest verdict agree across hosts?
    agree = defaultdict(set)
    for t in tr:
        agree[(t["scenario"], t["round"])].add((t["honest_verdict"], t["honest_reason"]))
    disagree = {f"{k[0]}:{k[1]}": sorted(map(list, v)) for k, v in agree.items() if len(v) > 1}
    per_host = {}
    for lab in sorted({t["label"] for t in tr}):
        ts = [t for t in tr if t["label"] == lab]
        L = next(l for l in link if l["label"] == lab)
        per_host[lab] = {
            "machine": L["hello"]["machine"], "torch": L["hello"]["torch"],
            "requests": len(ts), "bytes_per_request_median": med([t["bytes"] for t in ts]),
            "ping_ms_median": L["ping_ms_median"], "probe_MBps": L["probe_MBps"],
            "recv_sec_median": med([t["recv_sec"] for t in ts]),
            "replay_sec_median": med([t["replay_sec"] for t in ts if t["replay_sec"]]),
            "replay_sec_p95": p95([t["replay_sec"] for t in ts if t["replay_sec"]]),
            "sign_ms_median": 1e3*med([t["sign_sec"] for t in ts if t["sign_sec"]]),
            "network_sec_median": med([t["network_sec"] for t in ts]),
            "rtt_sec_median": med([t["rtt_sec"] for t in ts]),
            "rtt_sec_max": max(t["rtt_sec"] for t in ts),
        }
    hr = [r for r in rows if r["scenario"] == "honest"]
    out[mode] = {
        "N1": n1, "N1_pass": n1["as_expected"] == n1["rows"] == 45,
        "N2": {k: f"{v[0]}/{v[1]}" for k, v in n2_by.items()},
        "N2_pass": all(v[0] == v[1] == 5 for v in n2_by.values()) and len(n2_by) == 4,
        "honest_verdict_disagreements": disagree,
        "honest_round_sec_median": med([r["round_sec"] for r in hr]),
        "honest_round_sec_max": max(r["round_sec"] for r in hr),
        "all_round_sec_median": med([r["round_sec"] for r in rows]),
        "all_round_sec_max": max(r["round_sec"] for r in rows),
        "wall_sec": json.load(open(d / "wall.json"))["wall_sec"],
        "bytes_total": sum(t["bytes"] for t in tr),
        "load_avg_at_end": s.get("load_avg_at_end"),
        "per_host": per_host,
    }
json.dump(out, open(ROOT / "analysis.json", "w"), indent=1)
print(json.dumps(out, indent=1))
