"""E4 C1: CodeBERT fine-tuned on function text, same CV folds (PROTOCOL.md §6).
microsoft/codebert-base, max 256 tokens, batch 16, AdamW 2e-5 (wd 0.01), 3 epochs, fold
class weights N/(K*N_c), final-epoch model, GPU. View: anon (default) or raw.

Usage: iotj_codebert.py --fold K --seed S [--view anon|raw]
"""
from __future__ import annotations
import argparse, json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import yaml
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402
import iotj_text as T  # noqa: E402
from src.fgat_v3_federated import read_manifest_v3  # noqa: E402

NAME = "microsoft/codebert-base"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--view", default="anon", choices=["anon", "raw"])
    a = ap.parse_args()
    tag = f"codebert_{a.view}_f{a.fold}_s{a.seed}"
    dest = ROOT / "iotj_experiments/results/predictions" / f"codebert_{a.view}" / f"{tag}__test.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print("exists", dest); return 0
    cfg = yaml.safe_load((ROOT / f"iotj_experiments/configs/cv/fold{a.fold}/s{a.seed}/centralized.yaml").read_text())
    sd = ROOT / cfg["dataset"]["split_dir"]
    tr, te = read_manifest_v3(sd, "train"), read_manifest_v3(sd, "test")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=4).to(dev)
    def enc(entries):
        return [tok(T.view(e["function_id"], a.view), truncation=True, max_length=256)["input_ids"] for e in entries]
    Xtr, ytr = enc(tr["entries"]), [e["label"] for e in tr["entries"]]
    Xte = enc(te["entries"])
    def batchify(ids):
        L = max(len(x) for x in ids)
        inp = torch.full((len(ids), L), tok.pad_token_id)
        att = torch.zeros((len(ids), L), dtype=torch.long)
        for i, x in enumerate(ids):
            inp[i, :len(x)] = torch.tensor(x); att[i, :len(x)] = 1
        return inp.to(dev), att.to(dev)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cfg["dataset"]["class_weights"], dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scaler = torch.amp.GradScaler()
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time(); losses = []
    for ep in range(3):
        model.train(); perm = torch.randperm(len(Xtr), generator=g).tolist(); tot = nb = 0
        for i in range(0, len(perm), 16):
            idx = perm[i:i + 16]
            inp, att = batchify([Xtr[j] for j in idx])
            y = torch.tensor([ytr[j] for j in idx], device=dev)
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(input_ids=inp, attention_mask=att).logits
            loss = crit(lg.float(), y)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tot += float(loss); nb += 1
        losses.append(tot / nb)
    train_sec = time.time() - t0
    model.eval(); rows = []
    with torch.no_grad():
        for e, x in zip(te["entries"], Xte):
            inp, att = batchify([x])
            lg = model(input_ids=inp, attention_mask=att).logits[0].float()
            rows.append({"function_id": e["function_id"], "label": e["label"], "pred": int(torch.argmax(lg)),
                         "probs": [round(float(p), 6) for p in torch.softmax(lg, 0)],
                         "family_id": e["family_id"], "unit": e["unit"], "isomorphic_input": e["isomorphic_input"]})
    meta = {"model": NAME, "view": a.view, "fold": a.fold, "seed": a.seed, "epochs": 3, "max_len": 256,
            "lr": 2e-5, "batch": 16, "epoch_mean_losses": losses, "train_sec": round(train_sec, 1),
            "truncated_train": sum(len(x) >= 256 for x in Xtr), "n_train": len(Xtr), "n_test": len(rows),
            "test_manifest_sha256": te["manifest_sha256"]}
    with open(dest, "w") as fh:
        fh.write(json.dumps({"_meta": meta}) + "\n")
        for r in rows: fh.write(json.dumps(r) + "\n")
    acc = sum(r["pred"] == r["label"] for r in rows) / len(rows)
    print(json.dumps({**meta, "acc": round(acc, 4)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
