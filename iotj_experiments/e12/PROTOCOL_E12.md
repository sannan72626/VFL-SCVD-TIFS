# PROTOCOL E12 — IoT-application contract case study

Written 2026-12-24, before any model inference or Slither run on this corpus. The file is
hashed in PROTOCOL_E12.sha256 together with the corpus manifest and scripts.

## Purpose

Answers the expected reviewer comment that the evaluation uses no IoT contracts. E12 runs the
deployed detector on public Solidity contracts written for IoT applications and reports
what it flags. There are no ground-truth labels for these contracts, so E12 is a
**descriptive case study**: no F1, precision or recall is claimed. Precision of the flags is
estimated only by a manual source review (§5) that is disclosed as unblinded and done by the
author's AI assistant, not by an independent auditor.

## 1. Corpus (frozen before the run)

- Candidate repositories: (a) six repositories found by targeted web/GitHub search for
  IoT smart-contract code (device rental, IoT device management, door/lights endpoints,
  IoT data access, open device registry, MUD sharing); (b) GitHub repository search
  (`gh search repos`, language Solidity, sorted by stars, 2026-12-23/24) for the queries
  "iot", "iot device", "energy trading", "smart meter".
- Repository rule: not a fork; the repository description or contract code states an IoT
  device, sensor/metering, energy-trading or IoT-data application. Excluded:
  iotubeproject/iotube-contracts and WaltonChain/WaltonChain_CrossChain (cross-chain token
  bridges; "IoT" is branding only). Result: 22 repositories (list in `select.sh`).
- Commit: the default-branch HEAD at selection time, pinned per repository.
- File rule (`select.sh`): `.sol` blobs of ≥50 bytes whose path does not match tests,
  migrations, mocks, interfaces, `node_modules`, `openzeppelin`, `lib/`, `ens/`, Truffle
  samples (MetaCoin, ConvertLib), generic re-implementations (ERC20, ABDKMathQuad,
  ECRecovery, MerkleProof), Hardhat/Azure samples (Lock, HelloBlockchain), and the
  duplicated `truffle/` copy in shuzang/BBRAC. After download, files containing the
  "OpenZeppelin Contracts" header (2 flattened proxies) and one HelloWorld sample were
  excluded. Result: **69 files**, sha256 per file in `corpus_manifest.json`.
- Unit: every function-like node (function, modifier, constructor, fallback/receive) with a
  body, as produced by `src.graph_v3.function_nodes`. Dry run (graphs only, no model):
  580 functions build, 34 have no body, 0 build failures.
- Licences vary (several repositories have none). The corpus is used for analysis only; the
  paper cites repositories and does not redistribute their code.

## 2. Model

The five E1 FedAvg fold models of seed 20261124
(`iotj_experiments/runs/cv/iotj_cv_f{0..4}_s20261124_fedavg`), loaded with
`load_run_checkpoint_v3` and run under `model_binding.bound_inference` on CPU. Per function:
the five predictions, the softmax vectors, the majority class (≥3/5 votes; otherwise
"no majority") and the number of votes.

## 3. Slither

Same detector mapping as E4 C3: reentrancy-{eth,no-eth,benign,events,unlimited-gas} → class
1, timestamp → class 3. solc chosen by `iotj_slither.candidates(pragma)`; framework forced to
solc (no build tools are run). Files that do not compile (e.g. unresolved package imports)
are reported as not analysed; no packages are installed to make them compile.

## 4. Outcomes reported

- Q1: counts of majority predictions per class, unanimous (5/5) counts, and the vote
  histogram.
- Q2: Slither compile rate; functions flagged by Slither per class; overlap with the model's
  majority class (reentrancy and timestamp only; Slither has no arithmetic mapping here).
- Q3: per-function inference time on the host (total / 580), for context only.
- Q4: manual review (§5).

Expected: few reentrancy/timestamp flags; many "arithmetic" flags on ≥0.8 contracts, which
are expected to be false positives because 0.8 arithmetic is checked by default and the
training data are mostly 0.4/0.5. This expectation is stated here so the result cannot be
re-framed afterwards.

## 5. Manual review

- Set R = functions with a non-clean majority prediction, plus functions Slither flags.
  If |R| ≤ 80 all are reviewed; otherwise a random sample of 80 drawn with
  `random.Random(20261224).sample(sorted(R by (file, start_byte)), 80)`, stratified by
  nothing; the sampling is reported.
- Each reviewed function gets, for each flagged class, one of **plausible**, **false
  positive**, **unclear**, with a one-line reason, using these criteria:
  - reentrancy: an external call (call/send/transfer/interface call) followed by a write
    of contract state in the same function, with no reentrancy guard; plausible even if
    the impact is low;
  - arithmetic: `+ - *` on values a caller can influence, with no SafeMath, either in a
    compiler <0.8 or inside `unchecked` in ≥0.8; checked 0.8 arithmetic is a false
    positive;
  - timestamp: `block.timestamp`/`now` decides a branch that moves value or access, or
    is used as randomness.
- Review output: `iotj_experiments/results/e12/manual_review.jsonl`. The review is done
  after the run, with the model and Slither flags visible (not blinded); this is stated in
  the paper.

## 6. Failure rules

- A crash in inference or Slither: fix, record in DEVIATIONS.md, rerun once.
- Poor results are reported as they are.

## 7. Paper scope

One short subsection: the corpus, the flag counts, the review precision with its caveats,
and what it says about deployment (version shift to ≥0.8; the need for pragma-aware
post-filters). No accuracy claim on IoT contracts.
