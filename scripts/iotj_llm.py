"""E4 C2: zero-shot code LLM via local ollama on the pooled CV test functions (PROTOCOL.md §6).
Model qwen2.5-coder:7b (default), temperature 0, seed 0, anonymised view + the file's pragma
line. Answer letter A-D; anything unparseable counts as 'none' and is counted.
"""
from __future__ import annotations
import json, re, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import iotj_text as T  # noqa: E402

PROMPT = """You are a smart-contract security auditor. Classify the Solidity function below into exactly one category.
A) none: no reentrancy, no integer overflow/underflow, no timestamp dependence
B) reentrancy
C) integer overflow/underflow
D) timestamp dependence (block.timestamp / now used in a security-relevant way)
Identifiers have been renamed to v1, v2, ... The contract is compiled with: pragma solidity {pragma};
Answer with a single letter (A, B, C or D) and nothing else.

```solidity
{code}
```"""
MAP = {"A": 0, "B": 1, "C": 2, "D": 3}


def ask(model: str, prompt: str) -> tuple[str, float]:
    body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0, "seed": 0, "num_predict": 8}}).encode()
    t0 = time.time()
    req = urllib.request.Request("http://localhost:11434/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read())["response"]
    return resp, time.time() - t0


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-coder:7b"
    F = {f["function_id"]: f for f in json.loads((ROOT / "data/function_graphs_v3/functions.json").read_text())}
    dest = ROOT / "iotj_experiments/results/predictions/llm" / f"{model.replace(':', '_')}.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if dest.exists():
        done = {json.loads(l).get("function_id") for l in open(dest)}
    with open(dest, "a") as fh:
        if not done:
            fh.write(json.dumps({"_meta": {"model": model, "prompt_template": PROMPT, "temperature": 0,
                                           "seed": 0, "view": "anon"}}) + "\n")
        for k in range(5):
            for e in json.loads((ROOT / f"iotj_experiments/splits/cv5_fold{k}/test.json").read_text())["entries"]:
                if e["function_id"] in done:
                    continue
                prompt = PROMPT.format(pragma=F[e["function_id"]]["pragma"], code=T.view(e["function_id"], "anon"))
                resp, dt = ask(model, prompt)
                m = re.search(r"\b([ABCD])\b", resp.strip().upper()) or re.match(r"\s*([ABCD])", resp.strip().upper())
                pred = MAP[m.group(1)] if m else 0
                fh.write(json.dumps({"function_id": e["function_id"], "label": e["label"], "pred": pred,
                                     "parsed": bool(m), "response": resp[:40], "sec": round(dt, 2), "fold": k,
                                     "family_id": e["family_id"], "unit": e["unit"],
                                     "isomorphic_input": e["isomorphic_input"]}) + "\n")
                fh.flush()
    print("done", model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
