# IoT-J revision experiments: protocol (fixed before execution)

Date fixed: 2026-12-08. Branch `phase1-technical-consistency`, HEAD `a0b55b8`. This
protocol is written for the author team and, if requested, for reviewers. It fixes the
experiments that answer the open reviewer concerns listed in
`paper/VFL_SANNAN__IEEE_IoT_revised/REVISION_NOTES.md` §3, before any of them is run.

What existed before this protocol was written:
- the CV fold manifests (§2), built by `scripts/iotj_build_cv_folds.py`;
- the run configs (§3), written by `scripts/iotj_write_configs.py`;
- one reproduction run of the frozen centralized configuration, which is a determinism
  check and not an outcome.

No CV, seed, ablation or baseline model had been trained or scored. Fold construction
uses labels, families and units only, never model outputs.

Nothing under `exploratory_protocol_v1/`, `explv1_execution/`, `outputs/`, `configs/` or
`src/` is modified. All new artefacts go to `iotj_experiments/` and `scripts/iotj_*.py`.
All training runs use the mock chain with `PURECHAIN_PRIVATE_KEY` unset.

## 1. Questions

| ID | Reviewer concern | Question |
|---|---|---|
| E1 | Larger test set; statistics | Pooled over a grouped 5-fold CV with about 10× more held-out vulnerable functions, how do centralized, local-only and FedAvg training compare? |
| E2 | Multiple seeds | How much do the frozen-split results move across 5 seeds? |
| E3 | Retrained ablations | Which parts of FunctionGATv3 (relation types, attention, message passing, depth, normalisation, feature groups) matter? |
| E4 | External baselines on the same splits | How do GCN, GIN, GraphSAGE, CodeBERT, a zero-shot code LLM and Slither perform on the same CV test functions? |
| E5 | Independent validators | Does the quorum rule hold when validators are separate OS processes with separate keys, including under faulty, Byzantine and forged inputs? |
| E6 | Edge or gateway hardware | What do inference and replay cost on CPU- and memory-limited gateway-class resources? |
| E7 | Real ledger | What are the commit latency, gas and storage cost of the provenance records on the live PureChain network? |

## 2. Data: grouped 5-fold CV (E1, E3, E4)

**Population.** The population is the 12,454 supervised rows of `data/function_graphs_v3`:
- 8,834 no-known-bug;
- 1,373 reentrancy;
- 1,110 arithmetic;
- 1,137 timestamp.

`family_id` comes from `V2.build_families(rows, 0.70)` and evidence units from
`V2.build_units`, exactly as in `scripts/build_split_manifests_v3.py`.
- There are 127 families and 47 units: 27 reentrancy, 12 arithmetic and 8 timestamp.
- No isomorphic input occurs in two units, and none carries two labels.

**Assignment.** Fold seed 20261208, deterministic.
- **Units:** processed per class. Unit ids are sorted, permuted with `rng.permutation`, then
  stably sorted by descending number of distinct inputs. Each unit goes to the fold with
  the fewest distinct inputs of its class.
- **Families:** the same ordering, by distinct negative inputs. Each family goes to the
  fold with the fewest distinct negative inputs.

**Fold k membership.**
- *Test:* negatives whose family is in k, plus positives whose unit is in k.
- *Train:* rows whose family is not in k, minus positives whose unit is in k.
- *Unused:* positives whose family is in k but whose unit is not.
- *Test deduplication:*
  - Test rows are removed if their isomorphic input or function text occurs in train.
  - Within test, one row is kept per isomorphic input and per function text.

**Pooled test set.** The five test folds pool to 962 distinct functions:

| Class | Distinct test functions | Evidence units |
|---|---|---|
| Clean | 901 | – |
| Reentrancy | 31 | 26 |
| Arithmetic | 20 | 12 |
| Timestamp | 10 | 8 |

The frozen split had 6 vulnerable test functions. This is the maximum the population
allows under template-unit disjointness. A ±0.10 95% interval on a per-class recall
would need about 97 independent positives per class, so per-class intervals stay wide,
and we say so.

**Caveat (stated in the paper).**
- Test positives are template-unit-disjoint from train. Their host family can still
  contribute other, clean functions to train.
- The subset of test positives whose family is also held out is reported separately as
  a strict-disjointness sensitivity analysis. It has 12 functions.
- Manifests are in `iotj_experiments/splits/cv5_fold{k}/`, in the fgat_v3 format with
  SHA256SUMS. No val or fltrust_root manifest exists for a fold.

## 3. E1/E2 training (federated pipeline, unchanged)

**Driver.** `scripts/iotj_run_fl.py --config <yaml>` calls the unmodified
`src.fl_loop.run`. The only runtime change replaces the pinned common-initialisation
digest with the one recomputed for the config's seed, through the same `_set_seed` and
`build_model_from_config` path.
- For seed 20261124 the recomputed value equals the pin (`61b58318…`).
- The reproduction run must reproduce the frozen centralized final-state digest.

**Configs.** Each config is the frozen exploratory_protocol_v1 config of its condition.
Only these values change:
- `seed`, `experiment_name`, `output_root`;
- for CV folds, `split_dir`, plus `class_weights` recomputed as N/(K·N_c) over the fold's
  training rows;
- `assignment_sha256`, from the same `family_source_stratified_allocation` with seed
  20261126 and 3 clients;
- `max_steps_per_round`, set to one complete pooled epoch.

Everything else is unchanged:
- conditions: centralized, local-only 0/1/2, three-client FedAvg;
- model: FunctionGATv3, 4×128, 4 heads, GroupNorm;
- schedule: 5 stages of one epoch, batch 16, Adam 1e-3, clip 1.0;
- selection: fixed final-stage model;
- verification: 4 validators with quorum 3.

**Seeds.**
- E1: seeds 20261124, 20261201 and 20261202 × 5 folds × 5 conditions = 75 runs.
- E2: seeds 20261201–20261204 × 5 conditions on the frozen `data/splits/fgat_v3` = 20 runs.
  The existing explv1 runs supply seed 20261124 and are only read.

**Evaluation** (`scripts/iotj_evaluate.py`).
- Load each run's final-stage checkpoint with `load_run_checkpoint_v3`, which checks the
  sidecar, file hash and state digest.
- Predict each test function in eval mode with `torch.no_grad`, batch 1. The prediction is
  argmax of the logits, with no threshold or calibration.
- E2 scores the frozen val and test manifests. This is their first use for these seeds.

## 4. Metrics and statistics (all experiments that predict labels)

**Per seed.** Predictions are pooled over folds (E1) or taken on the split (E2). For each
pool we report:
- per-class recall and precision, with 95% Wilson intervals;
- macro-F1 over the 4 classes;
- balanced accuracy;
- clean false-positive rate (clean predicted as any vulnerable class);
- binary vulnerable recall (vulnerable predicted as any vulnerable class).

**Across seeds.** Mean ± SD of each metric, plus all per-seed values.

**Uncertainty from test-set composition.**
- Cluster bootstrap with 2,000 resamples, stratified by class. Clusters are evidence units
  for positives and families for negatives. Intervals are percentile.
- Paired differences (FedAvg − centralized, FedAvg − best local client, model − FunctionGATv3)
  are computed per resample on seed-averaged metrics, over the same test items.

**Claims.** No significance threshold is used. A difference is described as resolved only
if its 95% bootstrap interval excludes 0. Poor results are reported as they are.

## 5. E3 ablations and E4 graph baselines (standalone centralized trainer)

**Trainer.** `scripts/iotj_train_central.py` uses the same budget and recipe as the
centralized condition:
- 5 epochs over the fold's training rows, batch 16, shuffled;
- a fresh Adam (lr 1e-3) at each epoch, matching the fresh optimiser per stage;
- weighted cross-entropy with the fold's N/(K·N_c) weights;
- gradient clip 1.0;
- final-epoch model, CPU.

It runs 5 folds × 3 seeds (20261124, 20261201, 20261202).

**Variants.**
- **A0 full:** FunctionGATv3 unchanged. This is the reference for the trainer, and a
  consistency check against E1 centralized.
- **A1 untyped edges:** all 16 relations collapsed to one.
- **A2 no attention:** per-relation GATConv replaced with per-relation GraphConv (sum
  aggregation, RGCN-style). Root, norm, residual, JK and readout are unchanged.
- **A3 no message passing:** all edges removed. Node MLP with JK and mean+max readout.
- **A4 2 layers** instead of 4.
- **A5 no normalisation:** GroupNorm replaced with identity.
- **A6 no semantic feature groups:** the `builtin`, `call_kind`, `arith` and `writes`
  feature columns zeroed.
- **A7 syntax only:** only the `kind`, `field` and `depth` columns kept.
- **B1–B3 GCN, GIN, GraphSAGE:** 3 layers, hidden 128, untyped edges, mean+max pooling,
  2-layer MLP head, dropout 0.2.

## 6. E4 text, LLM and static-analysis baselines (same CV test functions)

**Text views.** Function source is `path[start_byte:end_byte]`. SolidiFI injected code
carries label-revealing names (`withdraw_balances_re_ent8`, `bug_tmstmp13`,
`transfer_intou30`) and comments (`//bug`, `<yes> <report>`). The graph features contain
no identifier names. The text models therefore use an **anonymised view**:
- comments are removed;
- every identifier that is not a Solidity keyword, elementary type or global built-in
  (`msg`, `block`, `now`, `call`, `send`, `transfer`, `value`, `timestamp`, `require`, …)
  is replaced by `v1, v2, …` in order of first occurrence within the function.

The raw view is used only as a leakage sensitivity run for CodeBERT.

**Baselines.**
- **C1 CodeBERT:** `microsoft/codebert-base` fine-tuned, max 256 tokens, batch 16, AdamW
  2e-5, weight decay 0.01, 3 epochs, fold class weights, final-epoch model.
  - 5 folds × 3 seeds on the anonymised view.
  - The raw view uses seed 20261124 only.
  - GPU (RTX 3050). The training rows are the same as the GNN's.
- **C2 zero-shot LLM:** `qwen2.5-coder:7b` through local ollama, temperature 0, seed 0.
  - It sees the anonymised view of each pooled test function, once.
  - It is asked to answer one of {none, reentrancy, integer overflow/underflow, timestamp
    dependence}.
  - An unparseable answer counts as `none` and is counted.
  - It receives no training data, so it is one evaluation over the 962 functions.
- **C3 Slither 0.10.4:** run on every source file that contains a pooled test function.
  - The solc version is chosen from the file's pragma among the installed versions.
  - Detector mapping:
    - `reentrancy-eth`, `reentrancy-no-eth`, `reentrancy-benign`, `reentrancy-events`
      and `reentrancy-unlimited-gas` → reentrancy;
    - `timestamp` → timestamp.
  - A function is flagged for a class if a mapped finding has a source element inside its
    byte range.
  - Reported: per-type recall on that type's test positives, and the flag rate on clean
    test functions. No arithmetic result (no corresponding detector) and no macro-F1.
  - Files that fail to compile are counted and their functions reported as "not analysed".

## 7. E5 independent validators

**Setup.** `scripts/iotj_validators.py` runs 4 validator processes and 1 coordinator on
localhost TCP.
- Each validator generates its own Ed25519 key in-process. The private key never leaves
  its process.
- The coordinator registers the public keys.
- Each validator independently replays a recorded FedAvg round: it reads the run's chain
  ledger and client artifacts and calls `src.validator.Validator.verify_round`. It then
  signs (run id, round, candidate digest, verdict, nonce).
- The coordinator accepts a round only with ≥3 valid OK signatures from distinct
  registered keys for the posted digest, with a fresh nonce.

**Scenarios.** All 5 stages of the E1 fold-0 seed-20261124 FedAvg run are tested:
1. Honest.
2. Tampered candidate: the posted global digest is altered.
3. Tampered client artifact.
4. One Byzantine validator that always says OK.
5. One that always says REJECT.
6. Three colluding validators that sign OK on a tampered candidate. This is expected to
   be accepted and shows the q = 3 limit.
7. Forged signature.
8. Replayed verdict from an earlier round.
9. Verdict from an unregistered key.

**Reported.** Decision per scenario and end-to-end latency per round: replay, signing,
transport and tally, with median and range.

## 8. E6 gateway-class emulation

**Setup.** Docker (`python:3.12-slim`), with the repository and the `.venv` site-packages
mounted read-only. Resource limits:
- `--cpus` 1, 2 and 4;
- `--memory` 1 GB and 2 GB.

These are cgroup limits on an x86 desktop CPU. They emulate a gateway's core count and
memory and are reported as **emulation, not device measurements**.

**Pipeline per function.** Read the source, parse it with tree-sitter, build the
graphs, run bound inference, and write a hashed prediction record. Measured:
- end-to-end latency at batch 1 (median and p95) over a fixed sample of 200 test functions;
- throughput;
- peak RSS;
- replay time of one recorded FedAvg round;
- model load time.

`scripts/iotj_edge_bench.py` is a standalone version, with instructions, for a real
Raspberry Pi or Jetson.

## 9. E7 live PureChain benchmark

**Script.** `scripts/iotj_purechain_bench.py` runs under system `python3` (`purechainlib`).
The private key is read from the environment only and is never printed or logged.
- It deploys fresh contracts and records them in
  `iotj_experiments/purechain/deployed_contracts.json`.
- It replays the commit sequence of the E1 fold-0 seed-20261124 FedAvg run:
  - 5 rounds;
  - 3 update hashes, 1 global record and 4 verdicts per round;
  - 10 prediction-record digests.
- It is dry-run first against the mock chain.

**Reported.**
- Per-transaction confirmation latency: median, p95 and range by transaction type.
- Gas used.
- Calldata and storage bytes per record.
- Sequential throughput.
- Failures and retries.

The live network's state, load and fee policy are outside our control and are reported
as observed, with date and time.

## 10. Reporting

All numbers in the manuscript come from files under `iotj_experiments/results/`. Any
deviation from this protocol (a crash, a timeout, a changed budget) is recorded in
`iotj_experiments/DEVIATIONS.md` and in the revision notes.
