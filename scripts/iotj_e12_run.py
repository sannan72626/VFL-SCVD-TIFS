"""E12: IoT-contract case study (PROTOCOL_E12.md).

Inputs: iotj_experiments/e12/corpus_manifest.json (frozen corpus, sha256 per file).
Model: the five E1 FedAvg fold models of seed 20261124, CPU, bound inference.
Slither: reentrancy-* -> class 1, timestamp -> class 3 (same mapping as E4 C3),
solc picked from the pragma (scripts/iotj_slither.candidates), framework forced to solc.
Outputs: iotj_experiments/results/e12/{functions.jsonl, slither_per_file.json, summary.json}

--graphs-only builds the graphs and writes nothing but a count (dry run; no model, no Slither).
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys, tempfile, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402
from src import graph_v3 as G  # noqa: E402

CLASSES = ["clean", "reentrancy", "arithmetic", "timestamp"]
RUNS = [f"iotj_experiments/runs/cv/iotj_cv_f{k}_s20261124_fedavg" for k in range(5)]
OUT = ROOT / "iotj_experiments/results/e12"


def functions(manifest):
    """Every function-like node with a body, in manifest order then source order."""
    for f in manifest["files"]:
        raw = (ROOT / f["corpus_path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == f["sha256"], f["corpus_path"]
        ctx = G.FileContext(raw)
        for i, fn in enumerate(G.function_nodes(ctx.tree.root_node)):
            name_node = fn.child_by_field_name("name")
            name = G._text(name_node) if name_node is not None else fn.type.removesuffix("_definition")
            cname, ckind = G._container_of(fn)
            rec = {"file": f["corpus_path"], "repo": f["repo"], "pragma": f["pragma"], "index": i,
                   "contract": cname, "container_kind": ckind, "function": name, "kind": fn.type,
                   "start_byte": fn.start_byte, "end_byte": fn.end_byte,
                   "start_line": fn.start_point[0] + 1, "version_context": ctx.version}
            if fn.child_by_field_name("body") is None:
                yield {**rec, "status": "no_body"}, None
                continue
            try:
                data = G.to_data(G.build_function(ctx, fn))
            except Exception as e:  # noqa: BLE001
                yield {**rec, "status": "build_failed", "error": f"{type(e).__name__}: {e}"}, None
                continue
            yield {**rec, "status": "ok", "model_input_hash": G.model_input_hash(data),
                   "num_nodes": int(data.num_nodes)}, data


def load_models():
    import yaml
    from src import model_binding as mb
    from src.fgat_v3_federated import load_run_checkpoint_v3
    from src.model import build_model_from_config
    out = []
    for rd in RUNS:
        cfg = yaml.safe_load((ROOT / rd / "config_used.yaml").read_text())
        model, side = load_run_checkpoint_v3(ROOT / rd / "results/artifacts/global_model_final_stage.pt",
                                             lambda: build_model_from_config(cfg))
        ident = mb.ActiveModelIdentity(state_digest=side["model_state_sha256"],
                                       raw_state_sha256=side["model_state_raw_sha256"],
                                       origin=side["model_origin"], accepted_round=side["model_accepted_round"])
        model.eval()
        out.append((rd, model, ident))
    return out


def predict(models, data):
    from src import model_binding as mb
    from src.model_dispatch import graph_forward
    b = Batch.from_data_list([data])
    preds, probs = [], []
    for _, model, ident in models:
        with mb.bound_inference(model, ident):
            lg, _ = graph_forward(model, b)
        lg = lg[0]
        preds.append(int(torch.argmax(lg).item()))
        probs.append([round(float(p), 6) for p in torch.softmax(lg, 0)])
    return preds, probs


def slither(path: Path, pragma: str | None):
    from iotj_slither import ART, DETS, candidates
    rec = {"attempts": []}
    for v in candidates(pragma):
        with tempfile.TemporaryDirectory() as td:
            jf = Path(td) / "out.json"
            t0 = time.time()
            try:
                subprocess.run(["slither", str(path), "--compile-force-framework", "solc",
                                "--solc", str(ART / f"solc-{v}" / f"solc-{v}"),
                                "--detect", ",".join(DETS), "--json", str(jf)],
                               cwd=td, capture_output=True, text=True, timeout=300)
            except subprocess.TimeoutExpired:
                rec["attempts"].append({"solc": v, "ok": False, "timeout": True}); continue
            ok = jf.exists() and json.loads(jf.read_text()).get("success")
            rec["attempts"].append({"solc": v, "ok": bool(ok), "sec": round(time.time() - t0, 2)})
            if ok:
                res = json.loads(jf.read_text())
                rec["solc"] = v
                rec["findings"] = [{"check": d["check"], "impact": d.get("impact"),
                                    "offsets": [el["source_mapping"]["start"] for el in d.get("elements", [])
                                                if el.get("source_mapping", {}).get("start") is not None]}
                                   for d in res.get("results", {}).get("detectors", []) if d["check"] in DETS]
                break
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs-only", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    manifest = json.loads((ROOT / "iotj_experiments/e12/corpus_manifest.json").read_text())
    if a.graphs_only:
        c = Counter(r["status"] for r, _ in functions(manifest))
        print(dict(c)); return 0
    from iotj_slither import DETS
    OUT.mkdir(parents=True, exist_ok=True)
    models = load_models()
    rows, t0 = [], time.time()
    for rec, data in functions(manifest):
        if data is not None:
            preds, probs = predict(models, data)
            votes = Counter(preds)
            top, n = votes.most_common(1)[0]
            rec.update({"fold_preds": preds, "fold_probs": probs, "consensus": top if n >= 3 else None,
                        "consensus_votes": n, "any_fold_nonclean": any(p != 0 for p in preds)})
        rows.append(rec)
    infer_sec = time.time() - t0
    sl = {}
    for f in manifest["files"]:
        sl[f["corpus_path"]] = slither(ROOT / f["corpus_path"], f["pragma"])
        print("slither", f["corpus_path"], sl[f["corpus_path"]].get("solc"), flush=True)
    for r in rows:
        s = sl[r["file"]]
        r["slither_analysed"] = "solc" in s
        cls = set()
        for fd in s.get("findings", []):
            if any(r["start_byte"] <= o < r["end_byte"] for o in fd["offsets"]):
                cls.add(DETS[fd["check"]])
        r["slither_flag_reentrancy"] = 1 in cls
        r["slither_flag_timestamp"] = 3 in cls
    with open(OUT / "functions.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    (OUT / "slither_per_file.json").write_text(json.dumps(sl, indent=1))
    ok = [r for r in rows if r["status"] == "ok"]
    summary = {
        "files": len(manifest["files"]), "repos": len({f["repo"] for f in manifest["files"]}),
        "function_status": dict(Counter(r["status"] for r in rows)),
        "consensus_counts": {CLASSES[k] if k is not None else "no_majority": v
                             for k, v in Counter(r["consensus"] for r in ok).items()},
        "unanimous_counts": {CLASSES[k]: v for k, v in Counter(r["consensus"] for r in ok
                                                                if r["consensus_votes"] == 5).items()},
        "any_fold_nonclean": sum(r["any_fold_nonclean"] for r in ok),
        "agreement_hist": dict(sorted(Counter(r["consensus_votes"] for r in ok).items())),
        "inference_sec_total": round(infer_sec, 2),
        "slither_files_compiled": sum("solc" in s for s in sl.values()),
        "slither_functions_analysed": sum(r["slither_analysed"] for r in ok),
        "slither_flag_reentrancy": sum(r["slither_flag_reentrancy"] for r in ok),
        "slither_flag_timestamp": sum(r["slither_flag_timestamp"] for r in ok),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
