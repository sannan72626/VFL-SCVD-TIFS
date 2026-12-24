# PROTOCOL E11: Client poisoning and Multi-Krum (exploratory)

Status: written and hashed before any E11 result run. One functional dry run preceded it
(§6). Exploratory, not confirmatory.

## 1. Question

Reviewers are expected to ask what the verification layer does against **poisoned client
updates**, as opposed to a dishonest aggregator. E11 measures three things:

1. Whether the validator committee accepts a poisoned aggregate. The committee checks
   that the posted global model is the declared aggregate of the committed updates. It
   does not check that the updates are benign, so acceptance is expected. E11 makes this
   limitation explicit.
2. Whether every committed update stays attributable on the ledger, so that a poisoned
   contribution can be traced after the fact.
3. Whether a robust rule, Multi-Krum, which the validators recompute, removes the
   attacker, and what that rule costs when there is no attack.

## 2. Design

- **Data and folds.**
  - The five grouped CV folds of E1 (`iotj_experiments/splits/cv5_fold{0..4}`) and one
    seed, 20261124, the E1 seed shared by all folds.
  - Training reads only `train.json` and `client_train.json`. Evaluation reads only the
    fold's `test.json`.
  - `fltrust_root.json` is never opened. `data/splits/fgat_v3` is not used.
- **Clients.**
  - 6 clients. Family-atomic, source-stratified allocation as in E1, with the same
    allocation seed 20261126. Assignment hashes are in
    `iotj_experiments/configs/e11/e11_index.json`.
  - Client sizes are about 1.3k–1.65k functions.
- **Attacker.** Exactly one malicious client, `client_00` (about 1/6 of the data).
  `fl_loop` selects client_00 .. client_{k-1}, and k = round(6 · 1/6) = 1.
- **Attacks.** All are implemented in `src/client.py` and unchanged:
  - `sign_flip`: the local delta is negated.
  - `noise`: N(0, 5²) is added to every element of the local delta.
  - `label_flip`: labels y → (y+1) mod 4 during local training.
  - `none`: no attacker.
- **Aggregation rules.**
  - FedAvg.
  - Multi-Krum with f = 1 and m = n − 2f = 4 (`src/trust_aggregator.KrumAggregator`).
    The validators recompute the Krum selection (`krum_f = 1`).
- **Arms.** 2 rules × 4 attack conditions × 5 folds = **40 runs**. Configs are in
  `iotj_experiments/configs/e11/fold{k}/{rule}_{attack}.yaml`.
  - Each config is the E1 fedavg config of its fold, changed only in: name and output
    root, number of clients (6), assignment hash, rule/f, and the attack block.
  - Everything else is as in E1: 5 stages, 1 local epoch, batch 16, lr 1e-3, the fold's
    class weights, mock ledger, 4 validators, quorum 3.
- **Driver.** `scripts/iotj_e11_run.py` replaces `fl_loop.validate_config` for the run.
  - It checks the E11 fields itself.
  - It then calls the original check on a copy of the config with rule = fedavg and
    attacks off, so all other v3/full_training_v1 checks apply.
  - It appends an E11 caveat to the run provenance.
  - Everything else is `iotj_run_fl.py` plus the unmodified `fl_loop.run`. **No src file
    is changed.**
- **Execution.**
  - `scripts/iotj_e11_batch.py` runs 3 jobs × 4 threads, CPU only (`CUDA_VISIBLE_DEVICES=""`),
    with `PURECHAIN_PRIVATE_KEY` removed.
  - Outputs go to `iotj_experiments/runs/e11/`, logs to `iotj_experiments/logs/e11/`.
  - Order: fold 0 to fold 4; within a fold, fedavg_* then krum_*, attacks in the order
    none, sign_flip, noise, label_flip.
- **Evaluation.**
  - `scripts/iotj_evaluate.py` scores each final-stage checkpoint on the fold's test set
    and writes to `iotj_experiments/results/predictions/e11/`.
  - Predictions are pooled over the 5 folds: n = 962, the same pooled set as E1.
  - Metrics come from `scripts/iotj_stats.py`: `point_metrics` and the stratified cluster
    bootstrap with 2,000 resamples, seed 20261208.

## 3. Outcomes

| ID | Outcome | Measurement |
|---|---|---|
| P1 (primary, mechanism) | Validators accept poisoned FedAvg aggregates | For each FedAvg run with an attack (15 runs × 5 stages): finalized, num_ok, installed. |
| P2 | Attribution | For each attacked run and stage: the attacker's update hash is in the ledger's client update hashes, and the posted aggregate is the declared function of the committed updates. |
| P3 | Krum exclusion | For each attack: the number of the 25 Krum stages (5 folds × 5) in which client_00 gets weight 0 in the posted, validator-recomputed weights. Also how often honest clients are excluded in krum_none. |
| P4 | Effect on detection quality | Pooled macro-F1 (plus balanced accuracy, clean FPR, binary vulnerable recall) per arm, with 95% cluster-bootstrap CIs. Paired bootstrap differences: (a) attack − none within each rule; (b) krum − fedavg within each attack condition. |
| P5 (descriptive) | Run cost | Wall time per run; Krum aggregation time is not separately instrumented. |

**Expectations, stated before the runs.** None of these is a pass criterion.
- **P1:** 75/75 stages finalize 4/4 and install. Validators verify computation, not
  intent.
- **P2:** all attacked stages record the attacker's hash.
- **P3:**
  - noise: 25/25 exclusions.
  - sign_flip: most stages, at least 20/25.
  - label_flip: unclear. It may be indistinguishable after the first stages.
- **P4:**
  - fedavg_noise collapses, with macro-F1 well below fedavg_none, possibly to the
    trivial all-clean level.
  - krum_noise stays close to krum_none.
  - sign_flip and label_flip with 1/6 attackers degrade FedAvg less, possibly within the
    CI.
  - krum_none may score slightly below fedavg_none, because it discards 2 of 6 updates
    per round.
- With one seed and 962 test functions (61 positives), differences under about 0.05
  macro-F1 are not expected to be resolvable.

## 4. Failure handling

- **Validator rejections.** A stage rejected by the validators is a protocol failure
  under `fl_loop`. It is reported as a result, with the failure record, and is not
  rerun.
- **Crashes.** A run that crashes for an infrastructure reason (OOM, killed process) may
  be rerun once. The cause must first be recorded in `iotj_experiments/DEVIATIONS.md`
  (section E11). No silent reruns.
- **Unfavourable results.** All 40 runs are reported, whatever the outcome.

## 5. What may enter the paper

- **Allowed:**
  - P1–P4, in a short subsection or paragraph and one table: pooled macro-F1 per arm plus
    Krum exclusion counts;
  - the explicit statement that the protocol guarantees **aggregation integrity and
    attribution, not robustness**, and that robustness comes from the aggregation rule
    that the validators recompute.
- **Not claimed:**
  - robustness to adaptive attackers, colluding attackers (more than f), or backdoors;
  - any generalization beyond this dataset, one seed, and 1/6 attackers.

## 6. Pre-protocol dry run

- **Configuration.** One functional dry run: fold 0, krum_noise, output to the session
  scratch space with a renamed experiment.
- **Purpose.** To check that the v3 path accepts Multi-Krum end to end: aggregation,
  validator recomputation, installation.
- **Status.** Recorded in DEVIATIONS (D11a). The dry run is not a result.
