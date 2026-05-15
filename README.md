# Slice A — Verifiable Federated Learning for Smart Contract Vulnerability Detection on PureChain

A self-contained, runnable simulation for the conference paper artifact.

This project implements a federated learning system for smart contract vulnerability detection (SCVD) where:

- N organizations train a local SCVD classifier on their private Solidity datasets.
- Updates are aggregated off-chain using weighted FedAvg.
- Each round's update hashes, global model hash, and aggregation weights are committed to a mock PureChain (PoA²) ledger.
- An independent validator committee re-fetches the artifacts, recomputes the aggregation, and writes a verdict back on-chain.
- The system detects when an aggregator submits an inconsistent global model hash.

The point of this slice is **not** novel SCVD accuracy — it is **verifiable, auditable federated training** on a permissioned ledger. Trust-aware aggregation and vulnerability lifecycle tracking are deferred to the journal version.

---

## Directory layout

```
slice_a_vfl_scvd/
├── README.md                    # this file
├── requirements.txt
├── configs/
│   └── config.yaml              # all knobs in one place
├── src/
│   ├── data.py                  # synthetic Solidity-token dataset + IID/non-IID split
│   ├── model.py                 # lightweight Transformer SCVD classifier
│   ├── dp.py                    # gradient clipping + Gaussian noise
│   ├── hashing.py               # SHA-256 commitments over model state dicts
│   ├── mock_chain.py            # JSON-backed mock PureChain with three registries
│   ├── client.py                # local training + DP + commit
│   ├── aggregator.py            # weighted FedAvg + dishonest-aggregator simulation
│   ├── validator.py             # recompute, compare, vote
│   ├── attacks.py               # sign-flip / random / noise client attacks
│   ├── metrics.py               # accuracy, precision, recall, macro-F1, MCC
│   ├── plots.py                 # matplotlib figures from the run logs
│   └── fl_loop.py               # entry point — runs the whole simulation
├── scripts/
│   ├── run_baseline.sh          # plain FedAvg, no DP, no attack
│   ├── run_dp.sh                # FedAvg + differential privacy
│   ├── run_verify_attack.sh     # dishonest aggregator simulation
│   └── run_all.sh               # all four configurations back-to-back
├── tests/
│   ├── test_hashing.py
│   ├── test_aggregator.py
│   └── test_validator.py
└── outputs/                     # auto-populated at runtime
    ├── results/
    │   ├── round_metrics.csv    # appended in real time, one row per round
    │   ├── final_metrics.json
    │   ├── chain_ledger.json    # the mock PureChain state
    │   └── verification_log.json
    ├── figures/
    │   ├── accuracy_curve.png
    │   ├── loss_curve.png
    │   └── verification_outcomes.png
    └── logs/
        └── simulation.log
```

---

## Install

The project is CPU-friendly. No GPU required.

```bash
cd slice_a_vfl_scvd
python -m venv .venv
source .venv/bin/activate           # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.10–3.12.

---

## Run

### Quickest possible smoke test

```bash
python -m src.fl_loop --config configs/config.yaml
```

Default config: 5 clients, 10 rounds, 2 local epochs, IID split, no DP, no attack. Should finish in well under a minute on a laptop CPU.

### Real-time monitoring

While the simulation is running, open a second terminal and tail the per-round CSV:

```bash
tail -f outputs/results/round_metrics.csv
```

You will see rows appended as each round commits — accuracy, loss, hash digests, verifier verdicts, and on-chain commit latency.

The mock chain ledger is also written incrementally to `outputs/results/chain_ledger.json` and you can `cat` it between rounds to inspect what got anchored.

### The four headline experiments

```bash
bash scripts/run_baseline.sh        # FedAvg, IID, honest aggregator
bash scripts/run_dp.sh              # FedAvg + DP-SGD
bash scripts/run_verify_attack.sh   # honest training, dishonest aggregator
bash scripts/run_all.sh             # all of the above + non-IID variant
```

Each script overrides specific config keys via CLI flags. Outputs land in `outputs/<experiment_name>/`.

### Generating plots

Plots are produced automatically at the end of every run. To regenerate from existing CSVs without re-training:

```bash
python -m src.plots --results-dir outputs/results --figures-dir outputs/figures
```

---

## What the verification protocol actually does

In each round:

1. Each client trains locally, optionally adds DP noise, and computes `update_hash = SHA-256(state_dict_bytes)`.
2. Client posts `{client_id, round, update_hash}` to the on-chain `UpdateRegistry` and uploads the full update artifact to off-chain storage (here: the local filesystem).
3. The aggregator pulls all updates, runs weighted FedAvg, and posts `{round, global_model_hash, weights, client_update_hashes}` to the on-chain `ModelRegistry`.
4. Every validator independently:
   - Fetches client artifacts from off-chain storage.
   - Verifies each client's posted `update_hash` matches the artifact it just downloaded.
   - Recomputes the weighted aggregation using the weights from `ModelRegistry`.
   - Hashes the recomputed global model.
   - Compares against the aggregator-submitted hash.
5. Validators vote. With 2f+1 matching `OK` verdicts out of 3f+1 validators, the round is finalized; otherwise the round is rejected and the previous global model is retained.
6. The verdict is written to the `VerificationLog` contract.

The dishonest-aggregator experiment (`run_verify_attack.sh`) corrupts the `global_model_hash` posted on-chain so it no longer matches what the aggregator actually distributed. The validator committee detects the mismatch and rejects the round. This is the failure case that anchors the verifiability claim in the paper.

---

## What is *simulated* vs. *implemented*

Honest framing for the paper. The simulation:

| Component | Status |
|---|---|
| Local SCVD model training | Implemented (PyTorch) |
| Differential privacy (DP-SGD) | Implemented |
| Weighted FedAvg | Implemented |
| Hash-commitment verification | Implemented (real SHA-256) |
| Validator committee + voting | Implemented |
| Mock PureChain ledger | Implemented (JSON-backed, with PoA²-style validator quorum) |
| **Cryptographic secure aggregation (Bonawitz-style)** | **Not implemented — use the journal version's masking simulation** |
| Real PureChain RPC calls | Stubbed; mock-chain mode by default. A real `web3.py` adapter is left as a TODO with the interface in `src/mock_chain.py`. |

The paper should be precise about which parts are cryptographic and which are simulated. The verifiable-aggregation contribution is real: SHA-256 hashes are computed and compared on real bytes.

---

## Synthetic dataset

To keep the artifact self-contained and reproducible without third-party downloads, `src/data.py` generates a synthetic Solidity-token corpus with four labels: `clean`, `reentrancy`, `integer_overflow`, `timestamp_dependence`. Each label has characteristic token co-occurrence patterns (e.g., `call.value` + state-write-after-call for reentrancy) so the classifier can actually learn signal.

To swap in a real dataset (SmartBugs-Wild, ESC, or your own tokenized corpus), implement a `Dataset` subclass with the same `(input_ids, attention_mask, label)` interface and update the `dataset.loader` key in `configs/config.yaml`. The rest of the system is dataset-agnostic.

---

## Reproducibility

- `seed: 42` is set in `configs/config.yaml` and propagates to NumPy, PyTorch, and the dataset splitter.
- All runtime configs are dumped to `outputs/<experiment_name>/config_used.yaml`.
- The mock chain ledger is byte-for-byte deterministic given a fixed seed.

---

## Testing

```bash
pytest tests/ -v
```

The unit tests cover hash determinism, aggregator weight correctness, and validator detection of a tampered global hash.

---

## Citation hooks

Section 4 of the paper should reference the four headline experiments listed above. Each produces a separate JSON in `outputs/<experiment>/results/final_metrics.json` that is ready to drop into a LaTeX table.

For the related-work section, the closest prior systems and the gap this slice fills are summarized in the conversation that produced this artifact — see the introduction draft in the journal's writing folder.
