# VFL-SCVD: Federated Graph Learning with Aggregation Verification and Forensic Provenance for Smart Contract Vulnerability Assessment

Code, configurations, split manifests, pre-registered protocols and result records for the
manuscript of the same title, submitted to the **IEEE Internet of Things Journal (IoT-J)**.

VFL-SCVD lets organizations that operate IoT smart contracts (device registries,
access-control policies, energy trading) train a vulnerability detector jointly without
pooling source code, while keeping every result auditable:

- **Replay-verified aggregation.** Separately keyed validators recompute each federated
  aggregate from the committed client updates. A candidate model is installed only after a
  validator quorum approves it.
- **On-chain roles, quorum and finding lifecycle.** The `FLAuditRegistry` contract on
  PureChain, a permissioned proof-of-authority network, enforces them.
- **Forensic provenance.** Every finding is bound to its source function and to the
  accepted model that produced it.

The detector is FunctionGATv3, a relation-typed graph attention network over function-level
Solidity AST graphs.

## Main results (from the manuscript)

| Question | Result |
|---|---|
| Federated vs. centralized, grouped 5-fold CV (19,783 function graphs, 61 vulnerable test functions, 3 seeds) | 3-client FedAvg macro-F1 **0.725** vs. centralized **0.720**; FedAvg beat each client trained alone |
| Baselines on the same folds | GCN/GIN/GraphSAGE and anonymized CodeBERT performed similarly. Raw-source CodeBERT reached 0.948 through identifier leakage. Slither and zero-shot LLMs flagged 13–64% of clean functions, vs. 1–2% for FunctionGATv3 |
| Independent validators | Validators on one host and on four machines of two architectures returned identical verdicts. They rejected tampered, forged and replayed inputs, in a median 234 ms per round on one host and 0.63–1.08 s across machines |
| Live PureChain test network | Five training rounds were finalized with the offline digests. 16/16 adversarial scenarios behaved as specified. A keyless auditor detected substituted artifacts |
| Poisoning client | Replay accepted every poisoned FedAvg round, since replay verifies integrity and attribution, not robustness. Multi-Krum, recomputed by the validators, excluded the attacker in 72 of 75 rounds |
| Gateway-class hardware | About 40 ms per function under 1 CPU / 1 GB limits, 88 ms on a Raspberry Pi 5, and 107 ms (≈1 J) on a Jetson Orin Nano |
| Contracts from 22 IoT repositories (580 functions) | **Negative result:** the model labelled clean all 20 functions that Slither flagged, so IoT-specific training data are needed |

## Repository layout

```
src/                       core implementation (unchanged by the IoT-J experiments)
  graph_v3.py              Solidity -> function-level relation-typed AST graphs (tree-sitter)
  gat_model_v3.py          FunctionGATv3
  fgat_v3_federated.py     federated training of FunctionGATv3
  fl_loop.py               experiment entry point (FedAvg, Multi-Krum, FLTrust, DP-SGD)
  validator.py             replay validator
  lifecycle.py             finding lifecycle and provenance binding
  model_binding.py, provenance.py, splits.py, modes.py, ...
scripts/iotj_*.py          IoT-J experiments: fold building, configs, training, evaluation,
                           statistics, validators, edge benchmark, live chain, E11, E12
scripts/build_function_graphs_v3.py, scripts/build_split_manifests_v3.py
                           dataset and split builders
tests/                     pytest suite
data/function_graphs_v3/   function index, label ledger, sources, build info
                           (graph tensors are rebuilt, see below)
data/splits/fgat_v3/       frozen train/val/test split manifests
iotj_experiments/
  PROTOCOL.md (+ .sha256)  pre-registered protocol for E1-E7
  PROTOCOL_E8.md           live end-to-end PureChain deployment
  e9/ e10/ e11/ e12/       protocols (+ sha256), device setup scripts, E12 corpus manifest
  DEVIATIONS.md            every deviation from the protocols, with reasons
  configs/                 every run configuration
  splits/                  grouped 5-fold CV manifests
  purechain/contracts/     FLAuditRegistry.sol and the deployed test-network addresses
  results/                 predictions, statistics, validator and device records, E12 records
  logs/                    batch, evaluation and analysis logs
exploratory_protocol_v1/configs, EXPLORATORY_PROTOCOL_V1.md
                           frozen base configurations from which the IoT-J configs derive
```

Each protocol was written and its sha256 recorded before the runs it governs.
`iotj_experiments/DEVIATIONS.md` lists every departure from a protocol.

## Experiments

| ID | Topic | Protocol | Main scripts |
|---|---|---|---|
| E1–E4 | grouped CV, seeds, ablations, baselines (GNNs, CodeBERT, LLM, Slither) | `PROTOCOL.md` | `iotj_build_cv_folds.py`, `iotj_write_configs.py`, `iotj_run_fl.py`, `iotj_batch.py`, `iotj_train_central.py`, `iotj_codebert.py`, `iotj_llm.py`, `iotj_slither.py`, `iotj_evaluate.py`, `iotj_stats.py` |
| E5 | separately keyed validator processes | `PROTOCOL.md` | `iotj_validators.py` |
| E6 | gateway-class container | `PROTOCOL.md` | `iotj_edge_bench.py`, `e6/run_docker.sh` |
| E7 | PureChain cost | `PROTOCOL.md` | `iotj_purechain_bench.py` |
| E8 | live end-to-end deployment | `PROTOCOL_E8.md` | `iotj_live_chain.py`, `iotj_live_fl.py`, `iotj_live_e8b.py`, `iotj_live_e8e.py` |
| E9 | Raspberry Pi 5, Jetson Orin Nano | `e9/PROTOCOL_E9*.md` | `iotj_e9_make_bundle.py`, `iotj_e9_compare.py`, `e9/device/` |
| E10 | validators on separate machines | `e10/PROTOCOL_E10.md` | `iotj_validators_net.py`, `iotj_e10_analyze.py` |
| E11 | poisoning clients and Multi-Krum | `e11/PROTOCOL_E11.md` | `iotj_e11_write_configs.py`, `iotj_e11_batch.py`, `iotj_e11_analyze.py` |
| E12 | contracts from IoT applications | `e12/PROTOCOL_E12.md` | `iotj_e12_run.py` |

## Setup

Python 3.12, Linux. The results were produced with the versions pinned in `requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git submodule update --init          # SmartBugs-curated
git clone https://github.com/smartbugs/SolidiFI data/solidifi_repo
```

Optional tools:
- Slither 0.10.4 with `solc-select` (Slither baseline, E12);
- `transformers` (CodeBERT baseline);
- Ollama with `qwen2.5-coder:7b` (zero-shot LLM baseline);
- `web3`, `py-solc-x` and `eth-account` (live-chain experiments).

### Rebuild the graphs

The graph tensors (~150 MB) are not in the repository. Rebuild them with:

```bash
python scripts/build_function_graphs_v3.py --out data/function_graphs_v3
```

The rebuilt graphs can be checked against the committed records:
`graph_file_sha256` and `model_input_sha256` in `data/function_graphs_v3/functions.json`.

### Run an experiment

All training runs use the mock chain and need no key:

```bash
export CUDA_VISIBLE_DEVICES=""          # results were produced on CPU
python scripts/iotj_run_fl.py --config iotj_experiments/configs/cv/fold0/s20261202/fedavg.yaml
python scripts/iotj_evaluate.py iotj_experiments/results/predictions/cv \
       iotj_experiments/runs/cv/<run_dir> --splits test
python scripts/iotj_stats.py
```

Training several configurations at once:
`python scripts/iotj_batch.py <jobs> <threads> <file-with-one-config-path-per-line>`.

### PureChain (live experiments only)

The live experiments deploy `iotj_experiments/purechain/contracts/FLAuditRegistry.sol` to the
PureChain test network. The deployer key is read only from the `PURECHAIN_PRIVATE_KEY`
environment variable (see `.env.example`). Never put a key in a config or commit one.

## Not included

- **Run directories and checkpoints** (`iotj_experiments/runs/`, ~17 GB). Their predictions,
  ledgers and statistics are in `iotj_experiments/results/`.
- **The E12 IoT contracts.** They belong to their repositories' owners.
  `iotj_experiments/e12/corpus_manifest.json` lists every file with its repository, path and
  sha256. The `results/e12` records give per-function predictions, Slither flags and the
  review verdicts. The flag review was done by an AI coding assistant, unblinded; it is
  marked as such in each record.
- **FLTrust server root-set manifests** (`fltrust_root.json`). They are held out;
  `scripts/build_split_manifests_v3.py` regenerates the v3 one.
- **Device bundles and patched benchmark copies.**
  - The E9 bundle and the E8 patches contain third-party benchmark sources. Rebuild them
    with `scripts/iotj_e9_make_bundle.py` and `scripts/iotj_live_e8_patches.py`.
  - The E10 bundle holds only repository files. They are listed with their sha256 in
    `e10/e10_bundle.MANIFEST.sha256`.

## Earlier version

The T-IFS version of this repository is at commit `a0b55b8`. Its README results and
`outputs/paper_results_snapshot.json` came from a different (v1) dataset, split and model.
**They are superseded by the IoT-J results above.**

## Tests

```bash
pytest tests/
```

With the graphs rebuilt, all 444 tests pass, on CPU and without a key.

## Citation

```bibtex
@unpublished{khaliq2026vflscvd,
  title  = {Federated Graph Learning with Aggregation Verification and Forensic Provenance
            for Smart Contract Vulnerability Assessment},
  author = {Khaliq, Muhammad Sannan and Ahakonye, Love Allen Chijioke and Lee, Jae Min
            and Kim, Dong-Seong},
  note   = {Submitted to IEEE Internet of Things Journal},
  year   = {2026}
}
```

## License

MIT
