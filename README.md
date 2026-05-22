# VFL-SCVD: Verifiable Federated Learning for Smart Contract Vulnerability Detection

**IEEE Transactions on Information Forensics and Security (T-IFS) — submission artifact**

This repository contains the complete implementation, experiment configurations, and paper source for *VFL-SCVD*, a system that combines:

- **FunctionGAT**: a 4-layer JK-Net GAT operating on function-level Solidity AST graphs with 41-dimensional node features (AST structure + Slither security heuristics), achieving **95.97% centralised** and **95.86% federated** accuracy on SolidiFI (4-class)
- **Per-batch DP-SGD** with Poisson subsampling amplification: ε = 2.27 (δ = 10⁻⁵) at σ = 2.0, while accuracy *rises* to **96.50 ± 0.33%** (3-seed confirmed)
- **FLTrust** Byzantine-robust aggregation: fully recovers to 96.11% under 40% sign-flip attackers
- **PureChain** on-chain verifiability: every round's model hash and validator verdicts committed to a permissioned PoA ledger

---

## Results at a glance

| Condition | Acc (%) | F1 | ε |
|---|---|---|---|
| Centralised FunctionGAT (epoch 11) | 95.97 | — | — |
| FL IID, 5 clients (3-seed) | 95.86 ± 0.39 | 0.9251 | ∞ |
| FL Non-IID α=0.5 (3-seed) | 95.86 ± 0.78 | 0.9275 | ∞ |
| DP-SGD σ=1.0 (3-seed) | **96.68 ± 0.31** | 0.9427 | 6.60 |
| DP-SGD σ=2.0 (3-seed) | **96.50 ± 0.33** | 0.9392 | 2.27 |
| FLTrust + 40% sign-flip | 96.11 | 0.9238 | ∞ |
| FedAvg + 40% sign-flip | 44.65 | 0.154 | ∞ |

Full results with per-class breakdowns are in [`outputs/paper_results_snapshot.json`](outputs/paper_results_snapshot.json).

---

## Repository layout

```
VFL-SCVD-TIFS/
├── src/                          # core implementation
│   ├── fl_loop.py                # experiment entry point
│   ├── gat_model.py              # FunctionGAT (4-layer JK-Net GAT, 41-dim features)
│   ├── ast_parser.py             # Solidity → function-level AST graphs + Slither features
│   ├── client.py                 # local training + DP-SGD
│   ├── aggregator.py             # FedAvg / FLTrust aggregation
│   ├── validator.py              # hash-commitment validator committee
│   ├── purechain_adapter.py      # PureChain web3 adapter
│   ├── dp.py                     # DP-SGD with autodp SubsampleGaussianMechanism
│   ├── attacks.py                # sign-flip and noise attacks
│   └── ...
├── configs/                      # YAML experiment configs (one per paper result)
│   ├── config_fn_gat_dpsgd_s10.yaml      # DP-SGD σ=1.0, seed 42
│   ├── config_fn_gat_dpsgd_s20.yaml      # DP-SGD σ=2.0, seed 42
│   ├── config_fn_gat_fltrust_signflip40.yaml
│   ├── config_fn_gat_10clients.yaml
│   └── ...
├── contracts/                    # Solidity smart contracts + ABIs
│   ├── UpdateRegistry.sol
│   ├── ModelRegistry.sol
│   ├── VerificationLog.sol
│   └── abi/
├── data/                         # dataset build scripts
│   ├── build_function_dataset.py # builds function-level graph tensors from SolidiFI
│   ├── build_solidifi_dataset.py
│   ├── annotate_slither.py       # runs Slither to extract security features
│   └── function_manifest_slither.json
├── scripts/                      # experiment run scripts
│   ├── run_dpsgd_experiments.sh
│   ├── run_dpsgd_3seed.sh
│   ├── run_final_experiments.sh
│   └── ...
├── paper/
│   ├── main.tex                  # IEEE T-IFS manuscript
│   ├── references.bib
│   ├── figures/
│   └── main.pdf                  # compiled preprint
├── tests/
├── outputs/
│   └── paper_results_snapshot.json   # all experimental results (82 keys)
├── requirements.txt
└── .env.example                  # environment variable template
```

---

## Setup

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.10–3.12, CUDA-capable GPU recommended (experiments run in ~45s/round on an RTX-class GPU).

### 2. Set environment variables

```bash
cp .env.example .env
# Edit .env and fill in your PureChain private key
```

The private key is read exclusively from the `PURECHAIN_PRIVATE_KEY` environment variable — it is never stored in YAML configs.

### 3. Build the dataset

The graph tensor files (~2 GB) are not included in the repository. Rebuild them from the SolidiFI corpus:

```bash
# Clone SolidiFI (provides the raw Solidity contracts)
git clone https://github.com/smartbugs/SolidiFI data/solidifi_repo

# Build function-level graphs with Slither annotations
python data/build_function_dataset.py
python data/annotate_slither.py
```

Requires `solc` (v0.8.19) and `slither-analyzer` installed. See `requirements.txt` for exact versions.

### 4. Download the pre-trained checkpoint (optional)

The warm-start checkpoint (`outputs/paper1/best_slither_function_gat.pt`, 5.7 MB) is available as a [GitHub Release](../../releases). Download it to `outputs/paper1/` to skip the centralised pre-training step.

---

## Running experiments

All experiments are launched via `python -m src.fl_loop --config <config>` from the repo root. The YAML config controls all hyperparameters.

### Paper experiments (reproduce Table III–VII)

```bash
# FL IID baseline (seed 42)
python -m src.fl_loop --config configs/config_function_gat_slither.yaml

# DP-SGD σ=1.0, ε=6.60
python -m src.fl_loop --config configs/config_fn_gat_dpsgd_s10.yaml

# DP-SGD σ=2.0, ε=2.27
python -m src.fl_loop --config configs/config_fn_gat_dpsgd_s20.yaml

# FLTrust + 40% sign-flip attack
python -m src.fl_loop --config configs/config_fn_gat_fltrust_signflip40.yaml

# 10-client scalability
python -m src.fl_loop --config configs/config_fn_gat_10clients.yaml
```

### 3-seed statistical validation

```bash
bash scripts/run_dpsgd_3seed.sh        # DP-SGD seeds 123 and 7
bash scripts/run_seeded_experiments.sh  # IID/Non-IID seeds 123 and 7
```

### Using the mock chain (no PureChain node required)

Set `blockchain.backend: mock` in any config to run fully offline with the JSON-backed mock chain. All accuracy results are identical; chain latency is omitted.

---

## PureChain deployment

The paper experiments use a private PoA testnet (chainId = 900520900520, gasPrice = 0). The three registry contracts are already deployed at:

| Contract | Address |
|---|---|
| UpdateRegistry | `0x17e22A5baDBaCf3CeCC6f7D31b692F67FFe98236` |
| ModelRegistry | `0x59D58da5fe5b4C87eE6C60A7FA9DB01FA7dF8Ac0` |
| VerificationLog | `0x44DD0CB713cB924BB9D2cc6F666e34758dED4294` |

These are testnet addresses. Set `blockchain.force_redeploy: false` to reuse them (default).

---

## Verification protocol

Each FL round proceeds as follows:

1. Each client trains locally, computes `update_hash = SHA-256(state_dict_bytes)`, and posts the hash to `UpdateRegistry` on-chain.
2. The aggregator runs FedAvg (or FLTrust), computes `global_model_hash`, and posts to `ModelRegistry`.
3. Each validator independently re-downloads client updates, recomputes the aggregation, hashes the result, and compares against the on-chain hash.
4. With ≥ 3/4 validator `OK` votes, the round is **finalized**; otherwise the previous global model is retained and the event is logged in `VerificationLog`.

The dishonest-aggregator experiment confirms detection: 0/15 rounds finalized when the aggregator posts a corrupted hash.

---

## Tests

```bash
pytest tests/ -v
```

Covers hash determinism, aggregator correctness, and validator tamper detection.

---

## Citation

```bibtex
@article{vflscvd2026,
  title   = {Verifiable Federated Learning for Smart Contract Vulnerability Detection},
  author  = {[authors]},
  journal = {IEEE Transactions on Information Forensics and Security},
  year    = {2026}
}
```

---

## License

MIT
