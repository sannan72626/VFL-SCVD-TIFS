# Exploratory protocol v1: full-population FunctionGATv3 comparison

**Status: frozen and dry-run verified. Not yet executable end to end.** The comparison runs are blocked on four items of driver support, listed in §9. Nothing in this session trained, scored or selected a model.

`confirmatory_eligible = false`. Every result produced under this protocol is exploratory.

All artifacts are in `exploratory_protocol_v1/`. Paths below are relative to that directory unless they start with `src/`, `scripts/`, `tests/` or `data/`.

---

## 1. Population and question

**Population.** The frozen v3 training population, `data/splits/fgat_v3/train.json`.

| | |
|---|---|
| Manifest sha256 | `a2163f871002cd089dd1ec821c9c10a7e4bb983a80b65337b6e29fd7e8a2269d` |
| `client_train.json` | the same manifest sha256 and the same function-id multiset (checked on every build) |
| Rows | 7,376, each with a unique `function_id` |
| Classes 0 / 1 / 2 / 3 (clean / reentrancy / arithmetic / timestamp) | 6,243 / 588 / 208 / 337 |
| Source datasets (first component of `function_id`) | `solidifi` 6,874; `smartbugs_curated` 502 |
| Families | 88 (27 SolidiFI, 61 SmartBugs). No family mixes sources. |
| Evidence units | 27. The 1,133 positive rows each have a unit; the 6,243 clean rows have none. |
| Distinct inputs | 813 under E1, 812 under E2 (defined in §2.3). No equivalent-input group carries two different labels. |

All 7,376 rows are used. The new mode has:

- no 150-row cap;
- no 60-row diagnostic hold-out;
- no exclusion of the SolidiFI component;
- no fallback to the 502 SmartBugs rows;
- no transitive evidence-unit components.

Repeated rows are kept as they are.

**Question (exploratory).** With the same model, the same initialization, the same class weights and five visits to every training row, how do three regimes compare on the held-out splits?

1. a centrally trained model;
2. three models, each trained only on its own client's data;
3. a FedAvg model over the three clients.

This protocol only describes that comparison. It supports no confirmatory claim (§8).

---

## 2. Client allocation

### 2.1 Procedure

The procedure is `family_source_stratified_greedy_v1`, in `src/fgat_v3_federated.py: family_source_stratified_allocation`. It uses 3 clients and seed `20261126`.

1. **Ownership blocks.** Each complete family (`family_id`) is one ownership block. A family that spans two sources is refused. No family is ever split.
2. **Strata.** Each source dataset is a stratum. Strata are processed by descending row count, ties broken by name: `solidifi`, then `smartbugs_curated`.
3. **Order within a stratum.** One `numpy.random.default_rng(20261126)` is created for the whole run. For each stratum:
   - the family ids, sorted lexicographically, are permuted with `rng.permutation`;
   - the result is stably sorted by descending family size.

   The random permutation therefore only orders families of equal size.
4. **Placement.** Each family goes to the client with the fewest rows of the current stratum so far. Ties go to the client with the fewest rows overall, then to the lowest client index.
5. **Row order.** Rows keep train-manifest order inside each client. No row is dropped, duplicated or moved to improve balance.

**Assignment hash.** `assignment_sha256 = df2c952b22692cf0bc02c51fdc3afa79d772b2a5e5c556392106723cabaf1718`. It is the sha256 of the canonical JSON `[[function_id, client_index], …]` in manifest order, with separators `(",", ":")`.

The builder recomputes the allocation every time and refuses to continue if the result differs from the hash frozen in the config.

### 2.2 Achieved allocation

Source: `allocation_report.json`.

| | client_00 | client_01 | client_02 | Total |
|---|---|---|---|---|
| Rows | 2,469 | 2,454 | 2,453 | 7,376 |
| `solidifi` / `smartbugs_curated` | 2,302 / 167 | 2,287 / 167 | 2,285 / 168 | 6,874 / 502 |
| Class 0 / 1 / 2 / 3 | 2,128 / 188 / 47 / 106 | 2,058 / 202 / 72 / 122 | 2,057 / 198 / 89 / 109 | 6,243 / 588 / 208 / 337 |
| Families (SolidiFI + SmartBugs) | 30 (9 + 21) | 29 (9 + 20) | 29 (9 + 20) | 88 |
| Evidence units present (rows carrying one) | 18 (341) | 15 (396) | 17 (396) | 27 distinct (1,133) |
| Distinct inputs, E1 / E2 | 343 / 343 | 336 / 335 | 323 / 322 | 813 / 812 (union) |
| E1 groups with more than one row (rows in them; largest group) | 247 (2,373; 56) | 231 (2,349; 70) | 207 (2,337; 140) | |
| Batches per epoch at batch size 16 (size of last batch) | 155 (5) | 154 (6) | 154 (5) | |
| Row visits: per epoch / over 5 stages | 2,469 / 12,345 | 2,454 / 12,270 | 2,453 / 12,265 | 7,376 / 36,880 |

The SolidiFI families decide the balance. The largest are `base_30` (658 rows, client 0), `base_43` (570, client 1), and `base_28` (490) and `base_14` (461), both on client 2. The full placement order is in `assignment/assignment.json → allocation.assignment_order`. Per-family sizes and per-client multiplicity histograms are in `allocation_report.json → clients[*]`.

The class mix differs between clients. Client 0 has 47 arithmetic rows and client 2 has 89. This follows from family atomicity, and the protocol does not correct it.

### 2.3 Equivalence criteria, and overlap between clients

Two named criteria are used:

- **E1, exact model input** (`model_input_sha256`). A sha256 over the representation version, the node-feature dtype, shape and bytes, and the lexicographically sorted multiset of typed edges (`src/graph_v3.py: model_input_hash`). Two rows with the same E1 value give the model identical tensors.
- **E2, typed isomorphism class** (`isomorphic_input`). A union-find over E1 values. Two values are merged when their typed WL hashes are equal and a VF2 typed-isomorphism check passes (`scripts/build_function_graphs_v3.py`). Rows in one class are the same typed graph up to node renumbering.

The protocol allows clients to share inputs and evidence units. The sharing is reported below and not removed. Source: `allocation_report.json → cross_client_overlap`.

| Overlap between clients | Shared groups | In 2 / 3 clients | Rows in shared groups, all clients (c0 / c1 / c2) | Pairwise shared groups: 0&1, 0&2, 1&2 |
|---|---|---|---|---|
| Families | **0** | 0 / 0 | 0 | 0, 0, 0 |
| Evidence units | 12 of 27 | 1 / 11 | 1,117 (334 / 392 / 391) | 11, 12, 11 |
| E1, exact model input | 144 of 813 | 99 / 45 | 3,801 (1,107 / 1,177 / 1,517) | 75, 69, 90 |
| E2, typed isomorphism | 143 of 812 | 98 / 45 | 3,801 (1,107 / 1,177 / 1,517) | 75, 69, 89 |

The row counts behind each pairwise intersection are listed in the report. For example, the 90 E1 groups shared by clients 1 and 2 cover 995 rows of client 1 and 1,387 rows of client 2.

**What this means.** About half the training rows (3,801 of 7,376) have an exact copy of their model input at another client. The clients are therefore not independent in input space. Gaps between local-only and federated or centralized results must be read with that in mind.

### 2.4 Assertions

All of these held when the allocation was built and again in the dry run (`allocation_report.json → checks`; `dry_run/results.json`):

- exactly 7,376 rows are assigned;
- the assigned function-id multiset equals the `train.json` multiset;
- no row is missing and no row is assigned twice;
- class counts are (6243, 588, 208, 337) and source counts (6874, 502) before and after allocation;
- no family is split;
- every client is non-empty and contains both sources.

### 2.5 Files

| File | sha256 |
|---|---|
| `assignment/client_00.json` (2,469 rows: function_id, family, source, label, unit, E1, E2, graph sha) | `9377a601…` |
| `assignment/client_01.json` | `f1910d84…` |
| `assignment/client_02.json` | `bb360468…` |
| `assignment/assignment.json` (procedure record, family → client, row → client) | `8f839919…` |

The full hashes are in `allocation_report.json → files_written_sha256` and `SHA256SUMS`.

---

## 3. Comparison conditions

There are five configs in `configs/`. All derive from the official smoke run's resolved config, `v3_integration/runs/v3_smoke_fgat_v3_fedavg_final/config_used.yaml` (sha256 `5073bbf1…`). That file was read, not changed.

| Condition | Config | `training_view` | `clients.num_clients` | Data per stage |
|---|---|---|---|---|
| Centralized | `centralized.yaml` | `pooled` | 1 | all 7,376 rows |
| Local-only, client 0 | `local_client_00.yaml` | `client_00` | 1 | the 2,469 rows of client_00 |
| Local-only, client 1 | `local_client_01.yaml` | `client_01` | 1 | the 2,454 rows of client_01 |
| Local-only, client 2 | `local_client_02.yaml` | `client_02` | 1 | the 2,453 rows of client_02 |
| FedAvg | `fedavg.yaml` | `all_clients` | 3 | each client its own rows; all 3 take part in every round |

**Shared settings in all five configs:**

- **Model:** `function_gat_v3`, representation `fgat-v3.0`, 281 node features, 16 relations, hidden size 128, 4 heads, 4 layers, dropout 0.2, GroupNorm with 8 groups.
- **Model identity:** `identity_sha256` `92a232bc…`; state schema `c034f210…` (222 float32 tensors, 1,464,964 parameters).
- **Data settings:** `population: full_training_v1`, `ownership: source_family`, `allocation_clients: 3`, `allocation_seed: 20261126`, `assignment_sha256: df2c952b…`, `selection_split: null`, `evaluate_test: false`.
- **Federated settings:** `participation_rate` 1.0, `rounds` 5, `local_epochs` 1, `batch_size` 16, `learning_rate` 0.001, `max_steps_per_round` 461, `fedprox_mu` 0, no init checkpoint.
- **Other:** DP off, SecAgg off, `aggregation.rule` fedavg, mock chain, 4 validators, quorum 3, seed 20261124, no attack.

Against `fedavg.yaml`, the four other configs differ only in `experiment_name`, `dataset.training_view` and `clients.num_clients` (`configs/CONFIG_HASHES.json → keys_differing_from_fedavg`).

**Centralized and local-only runs** go through the same verifiable loop with one client. FedAvg over a single update has weight 1.0, the same in the aggregator and in the validators' recomputation (`n_k / Σ n_j`). So aggregation leaves the client's state unchanged, and each stage still goes through commitment, validator quorum and installation. This has only been checked at construction time. No round has been executed (§9).

**Hashes**

| Config | File sha256 | Canonical parse sha256 |
|---|---|---|
| `centralized.yaml` | `9d0655e4eb6cbd0b…` | `d3dd0602e919d334…` |
| `local_client_00.yaml` | `cb7a7f90b51a305c…` | `bb8461a2f5958f0a…` |
| `local_client_01.yaml` | `c6d64f6d56bb31ea…` | `b5f4843f53c120b2…` |
| `local_client_02.yaml` | `3ec5586e5b6c5be9…` | `c066ba5606d04d45…` |
| `fedavg.yaml` | `cbb0ba5964d6881d…` | `852eb10aa768ca1f…` |

The full values are in `configs/CONFIG_HASHES.json`. The canonical hash is the sha256 of `json.dumps(parsed, sort_keys=True, separators=(",", ":"))`.

---

## 4. Initialization, optimizer and exposure

### Initialization

- Every condition starts from a fresh common initialization:
  - `_set_seed(20261124)` seeds Python, NumPy and torch;
  - the datasets are built;
  - `build_model_from_config` is called.

  This is `fl_loop.run`'s own order.
- Building the datasets does not touch the torch RNG. The dry run confirmed that the RNG state is identical before and after.
- All five conditions produced the same initial state digest, `61b58318ce73f28fa806f2608a8fece318b54cd0b2fb7a3b90130675d2aeb4dd`, with raw state sha256 `4aaa911e…`.
- No checkpoint is loaded.

### Stages

A stage is one round of the loop, and each condition has 5. In each stage, every training client:

1. loads the currently installed global state;
2. creates a **fresh `torch.optim.Adam`** with lr 1e-3 and torch's default betas, eps and weight decay;
3. runs **one complete epoch** over its rows. Shuffling uses `shuffle=True`, `drop_last=False` and the global torch RNG, which is seeded once per run;
4. returns its state for aggregation.

**Per batch:**

- the loss is `CrossEntropyLoss` with the declared class weights and mean reduction, i.e. normalized by the sum of the weights of the rows in the batch;
- then `clip_grad_norm_(max_norm=1.0)`, which is the existing behaviour with DP off;
- then one optimizer step.

GroupNorm models skip no single-graph batches.

**Optimizer-state convention.** This is the existing FedAvg convention, unchanged: Adam's moment estimates are discarded at the end of every stage, in every condition. The centralized and local-only runs therefore also reset Adam five times. This is the equivalent stage-level convention, and it is a property of the protocol, not an artefact of one condition.

**Step cap.** `max_steps_per_round` is 461 in every config, which is `ceil(7376/16)`, the longest epoch of any condition. It never binds: the builder refuses any cap below one full epoch of the view it builds, and the dry run counted the collated batches of each epoch exactly (461; 155, 154, 154). The smoke runs' 4-step cap is not used.

### Exposure

| Condition | Row visits | Optimizer steps (expected) |
|---|---|---|
| Centralized | 5 × 7,376 = **36,880** | 5 × 461 = 2,305 |
| Local-only, three runs together | 12,345 + 12,270 + 12,265 = **36,880** | 775 + 770 + 770 = 2,315 |
| FedAvg | 5 × (2,469 + 2,454 + 2,453) = **36,880** | 5 × (155 + 154 + 154) = 2,315 |

**What is matched.** Row visits are matched: each assigned row is seen five times in each condition.

**What is not matched.**

- Optimizer-step counts are not matched: 2,305 against 2,315.
- Per-model updates are not matched either. A local-only model takes about 770 steps and the centralized model 2,305.
- Elapsed time is not measured as a comparison quantity and is not matched.
- Shuffle orders differ between conditions, because the datasets differ.

---

## 5. Class weights, information sharing, aggregation weights

**Class weights.** w_c = N / (4 · N_c), with N = 7,376 and N_c = (6243, 588, 208, 337) counted over the training rows only.

| Class | Exact | float64, as written in the configs |
|---|---|---|
| 0 | 1844/6243 | 0.29537081531315074 |
| 1 | 461/147 | 3.1360544217687076 |
| 2 | 461/52 | 8.865384615384615 |
| 3 | 1844/337 | 5.471810089020772 |

- The loop casts the weights to float32: (0.2953708172, 3.1360545158, 8.8653850555, 5.4718098640).
- The same list appears in all five configs (asserted in the dry run and in `tests/test_full_training_allocation.py`).
- The full-training mode refuses `balanced_client_train`. That option would compute weights per view.

**Information assumption.** Every condition is given the global training class counts through these declared weights, **including the local-only condition**. A local-only client therefore knows the population-level class balance, not only its own. The validator caveat for this mode records this.

**FedAvg weights.** n_k / Σ_j n_j, with n_k the number of rows assigned to client k, repeated rows included:

- 2469/7376 = 0.33473;
- 1227/3688 = 0.33270;
- 2453/7376 = 0.33257.

Each client commits n_k = `len(dataset)` in its update metadata. The aggregator weights by it, and each validator recomputes the weights from the committed values.

**Repeated rows** stay in the data. This protocol does not deduplicate, weight by distinct input, or add a sampler.

---

## 6. Selection rule and failure rule

- **Final stage only.** The model of a condition is the model installed after stage 5, and nothing else. There is no best-round checkpoint, no early stopping and no hyperparameter search. No validation or test data is seen during training.
- **Protocol failure.** If any scheduled round of a condition is rejected by the validators, or its candidate is not installed, that condition has **no final-stage result**. It is reported as a protocol failure, with the failing round and reason.
  - An earlier retained model is never scored in its place.
  - A failed condition is not silently rerun with another seed. A rerun would be a new protocol version.
  - A run is also a protocol deviation if its completed row-visit count, from the batch exposure log, is not exactly the number in §4.
- **Local-only models.** The three are reported separately, as client_00, client_01 and client_02.
  - None is chosen as "best" after results are seen.
  - They are not ensembled.
  - They are not averaged into a single local-only number. Any summary across them, for example their mean and range, is stated here, in advance, as descriptive only.

---

## 7. Future evaluation (defined before any scoring)

This section fixes how the five final-stage models will be evaluated later. **This session did not parse or load any validation or test record.** It used only the aggregate counts in `split_report.json`: val 139 rows (135 / 2 / 1 / 1); test 201 rows (195 / 3 / 2 / 1).

### Scope

- Each final model is scored once on **val** and once on **test**, and the two are reported separately.
- Model checkpoints are identified by their state digests, which are fixed before evaluation.
- Strata:
  - pooled;
  - `solidifi`;
  - `smartbugs_curated`.

  The source of a row is the first component of its `function_id`, the same rule as in training.

### Predictions

- The predicted class is the `argmax` of the four logits. Ties go to the lowest class index, as `torch.argmax` does.
- There is no threshold, no calibration and no class-prior adjustment.

### What is reported per model, split and stratum

1. The class supports, i.e. the true counts per class.
2. The 4×4 confusion matrix of counts: rows are the true class, columns the predicted class.
3. These metrics, all computed from the confusion matrix:
   - accuracy;
   - per class, recall = TP/(TP+FN), precision = TP/(TP+FP) and F1 = 2TP/(2TP+FP+FN);
   - **macro-F1** and **balanced accuracy** (the mean of per-class recall);
   - a vulnerable-versus-clean collapse (classes 1, 2 and 3 against class 0): recall, precision and F1;
   - the distribution of predicted classes.
4. For accuracy and per-class recall, Wilson 95% intervals, as descriptive spread only.

### Absent classes and undefined metrics (fixed now)

| Case | Rule |
|---|---|
| A class has support 0 in the stratum | Its recall is **undefined**. It is reported as `null`, not 0. |
| A class is never predicted | Its precision is **undefined** (`null`, not 0). |
| F1 of a class | 2TP/(2TP+FP+FN). This is 0 when the class is present but never correctly predicted. It is undefined (`null`) only when the class is absent and never predicted. |
| **Macro-F1 and balanced accuracy** | Averaged over the classes **present** in that stratum's ground truth. The number of classes averaged is reported with every value. |
| A class that is absent but still predicted | Precision is 0 (TP = 0, FP > 0), recall is `null`, and F1 is 0. The false positives stay in the confusion matrix and in accuracy, but the class is not in the macro averages, because it is absent from the ground truth. |
| Vulnerable-versus-clean collapse | Undefined in the same way, if the stratum has no positives or no positive predictions. |
| A stratum with 0 rows | Reported as empty. No metric is computed. |
| Other undefined values | None is replaced by 0, 1 or interpolation. |

**Why this matters here.** With val and test supports of 1 to 3 for each vulnerable class, many per-stratum metrics will be undefined or will rest on one or two cases. Those values are reported as they are.

### Case-level error analysis

Every val and test row that is a false negative or false positive for at least one model gets a record:

- `function_id`, source, `family_id`, true class, and each model's predicted class and softmax probabilities;
- whether the row's E1 and E2 input groups occur in training, and if so with which labels, in which clients' partitions and with how many rows;
- whether its family or evidence unit occurs in training.

Agreement and disagreement between the five models is tabulated per case.

The training side of these lookups comes from the frozen `assignment/` files. The val and test side is read in the evaluation task, not before.

### Interpretation

- Differences between conditions are reported descriptively.
- No significance test is planned.
- Nothing here is a confirmatory test. `confirmatory_eligible` stays `false`.
- The split report's planning target of about 97 independent positives per class is far above the supports above.

---

## 8. Known limitations

1. **The loop cannot run this mode yet.** `fl_loop.run` refuses any config that has `dataset.population` with an `UnsupportedModeError`, before it writes anything. The refusal lists what is missing (§9). The existing non-subset v3 path is deliberately not used: it would open val and test, evaluate every round, keep a best-by-val-F1 model and evaluate test inside the run.
2. **Exploratory only.**
   - The split is not confirmatory-eligible.
   - Val and test have 1 to 3 positives per vulnerable class.
   - Clients share 144 exact model inputs (3,801 rows) and 12 evidence units.
   - Class balance differs between clients, because families are kept whole.
3. **Global class counts are shared with every condition**, local-only included, through the declared weights (§5).
4. **Neither steps nor time are matched** (§4). The local-only models each get about a third of the centralized model's optimizer steps.
5. **Adam is reset every stage in every condition.** This is a convention, not an optimum. It makes centralized training differ from ordinary multi-epoch Adam.
6. **Results come from one seed and one allocation.** No variance across seeds or allocations will be available. The allocation reflects the 27 large SolidiFI families. The other seed tried in the tests gives a different assignment.
7. **SolidiFI dominates.** The rows are 93% SolidiFI, so pooled numbers mostly describe SolidiFI. SmartBugs has 502 training rows, about 167 per client.
8. **No round has been executed.** That covers single-client stages through validators and installation, and five-round FedAvg on full partitions. Only construction was exercised. CPU wall-clock time is unknown.
9. **A naming detail of the loop.** In a single-client run the loop names its one client `client_00`, whatever the view. In local-only runs the allocation client is identified by `dataset.training_view` and the run's `split.training_view` record, not by the loop's client id.
10. **A misleading note.** Whenever `max_steps_per_round` is set, the loop adds the note "integration smoke: at most N optimizer steps per client per round" to `non_confirmatory_reasons`. Here the cap does not bind, and the note does not describe the run. The driver work in §9 should replace it with a cap-not-binding record.

---

## 9. Implementation support still missing

The comparison runs need these four items before they can execute. They are also recorded in code as `src/modes.py: FULL_TRAINING_DRIVER_MISSING`. None was substituted.

1. **Dispatch.** `fl_loop.run` must call `fgat_v3_federated.build_v3_full_training_datasets` with the config's allocation keys and `expected_assignment_sha256`, in place of `build_v3_federated_datasets`.
2. **A run without a selection set.**
   - No per-round evaluation set.
   - No lifecycle inference on val. The present loop does both on `mdata["selection"]` and would fail on `None`.
3. **Final-stage selection only.**
   - No best-by-selection-F1 checkpoint.
   - No test evaluation inside the training run.
   - The run must save the stage-5 installed model and its digest.
4. **Abort on any failed round.** If any scheduled round is rejected or not installed, the run must stop and record the protocol failure. The present loop continues with the retained model.

Adding these is a separate implementation task, with its own tests. Once they exist, `refuse_unimplemented_full_training` is removed and the dry run is repeated against the new source.

---

## 10. What was done in this session

### Code changes

Three files changed. Exact pre-edit copies, verified against the pre-session hashes, are in `provenance/session_source_changes/`. The diff is `session_source.patch`.

- `src/fgat_v3_federated.py` (`561c88e2…` → `e4101dc5…`): adds `family_source_stratified_allocation`, `assignment_sha256`, `full_training_view` and `build_v3_full_training_datasets`. `build_v3_federated_datasets` and the smoke path are unchanged.
- `src/modes.py` (`d4aea56b…` → `ea110c20…`): validates the new mode only when `dataset.population` is present, and adds `refuse_unimplemented_full_training`.
- `src/fl_loop.py` (`0f9d4612…` → `e16c431d…`): one import, and one call to the refusal right after `validate_config`. Nothing else.

Four files were added:

- `scripts/explv1_build_allocation.py`
- `scripts/explv1_write_configs.py`
- `scripts/explv1_dry_run.py`
- `tests/test_full_training_allocation.py`

### Source identity

| | Snapshot sha256 | Files |
|---|---|---|
| Before | `ec2fd1f6…` (`provenance/source_pre/`) | 150, dirty |
| After | `4fb06f92…` (`provenance/source_post/`) | 154 |

The snapshot after the edits is the source that the allocation, configs, dry run and tests ran on.

### Dry run

`scripts/explv1_dry_run.py` checks all five configs. `dry_run/results.json` has sha256 `4970263b…` and `all_checks_passed: true`. For each config it checked:

- `validate_config` accepts it;
- the loop's refusal raises, and `fl_loop.run` exits before creating the output directory;
- only `train` and `client_train` are opened, and the split record lists `val`, `test` and `fltrust_root` as not opened;
- the assignment equals the frozen hash and the train multiset, no family is split, every client is non-empty, and each view equals its frozen assignment file;
- no selection or test set exists, and no row is hidden;
- every graph file and its model-input hash are verified on load (7,376 rows in the centralized view and in the three-client view);
- the collated batch counts per epoch are as expected, and the cap covers the epoch;
- there are 36,880 row visits per condition;
- the initial digest is common to all five conditions;
- the evidence policy is `function_gat_v3` and the state-schema check passes;
- the client, FedAvg aggregator, validator and mock-chain constructors succeed.

**Nothing was trained or scored:** no forward pass, no backward pass, no optimizer step, no checkpoint, and no val/test record.

### Tests

| Run | Result |
|---|---|
| Focused: `tests/test_full_training_allocation.py` (allocation, modes accept/refuse, loop refusal, smoke behaviour unchanged, frozen hashes) | 34 passed |
| Bounded closure set | 235 passed, the same count as the closure run |
| `compat_v3guard` | 16 passed |

Training-dependent tests and the full suite were not run.

### Preservation

See `provenance/post_check.json`. Every file in the session's protected list was rechecked, and the existing inventories were reverified. Configs, outputs, logs, checkpoints, `v3_integration/`, `compat_v3guard/`, `v3_closure/`, the reports and the addenda are unchanged.

Commands are in `dry_run/COMMANDS.md`.

---

## 11. Commands for the later comparison

**Blocked until §9 is implemented.** Today each of these stops with `UnsupportedModeError` before writing anything.

```
PY='CUDA_VISIBLE_DEVICES="" PYTHONPATH=$S/ts_overlay:. env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B -W ignore'
$PY scripts/explv1_dry_run.py <fresh scratch dir>        # repeat on the post-driver source; must pass
$PY -m src.fl_loop --config exploratory_protocol_v1/configs/centralized.yaml
$PY -m src.fl_loop --config exploratory_protocol_v1/configs/local_client_00.yaml
$PY -m src.fl_loop --config exploratory_protocol_v1/configs/local_client_01.yaml
$PY -m src.fl_loop --config exploratory_protocol_v1/configs/local_client_02.yaml
$PY -m src.fl_loop --config exploratory_protocol_v1/configs/fedavg.yaml
```

- Runs are written to `exploratory_protocol_v1/runs/explv1_<condition>/`. The loop refuses to reuse an existing run directory.
- No CLI overrides are passed. `--rounds`, `--num_clients` and the other flags would change a frozen config.
- Evaluation under §7 is a separate, later step, run once on the five final-stage models.
