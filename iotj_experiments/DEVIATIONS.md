# Deviations from PROTOCOL.md and clarifications

PROTOCOL.md is unchanged; PROTOCOL.sha256 still verifies. This file lists every place
where execution differs from the protocol text, and every analysis choice the protocol
left open. All runs have completed.

## General

- **D0. Shared machine load.** E1/E2 (FL), E3/E4-graph (central trainer) and C1
  (CodeBERT, GPU) ran concurrently on one 12-core host. The load average was about 13–14.
  - Training-time figures (`train_sec`, per-run `sec`) are therefore wall-clock under
    contention, not clean timings.
  - Predictions are unaffected: training is deterministic per seed on CPU.
  - Timing experiments E5 and E6 were deferred until the host was otherwise idle (see D5e
    and D6b).

## E1/E2 and statistics

- **D1. Best local client.** The protocol does not say how the "best local client" in
  FedAvg − best local is chosen. `iotj_stats.py` picks the one client with the highest
  **seed-averaged test** macro-F1 (client 0 in both E1 and E2). Choosing on test favours
  the local baseline.
  - Client 1 is nearly tied with client 0 on CV (0.669 vs 0.670).
  - As a supplementary check, `scripts/iotj_fedavg_vs_locals.py` compares FedAvg with
    every local client, using the same resamples
    (`results/stats/fedavg_vs_each_local.json`).
  - Result: the macro-F1 differences are resolved for all three clients on CV
    (+0.056, +0.057, +0.074). On the frozen test, they are resolved against clients 1
    and 2 only.
- **D2. Incomplete seeds.** A seed is scored only when all its folds and conditions have
  predictions. Seeds with missing runs are listed as incomplete in
  `results/stats/summary.md` rather than scored. Outcome: all 75 E1 runs, 20 new E2 runs, 165 E3/E4-graph runs and
  20 CodeBERT runs completed, so no system is incomplete.

## E3 ablations

- **D3a. Parallelism change mid-queue.** After 57 of 165 jobs, a second 2-way worker was
  added. It takes the same queue in reverse order and uses atomic claim locks
  (`logs/e3_locks/`), so no job runs twice.
  - Each job's code, budget, seed and threads (2) are unchanged.
  - Only wall-clock `train_sec` is affected.

- **D3b. A3 parameter count.** A3 removes all edges but keeps the FunctionGATv3 module, so
  its GAT weights exist but receive no input. The reported parameter count (1,464,964)
  therefore equals A0's. The effective parameter count is lower.

## E4 baselines

- **D4a. LLM prompt includes the pragma line.** The C2 prompt contains the anonymised
  function and, in addition, the file's `pragma solidity` line. This lets the model judge
  whether Solidity ≥0.8 checked arithmetic applies, which the function body alone cannot
  show.
  - The GNN's features do not encode the pragma, so this gives the LLM context the GNN
    does not have. It does not reveal the label.
  - The prompt template is stored in the `_meta` line of the output file.
- **D4b. String literals are kept in the anonymised view.** The protocol removes comments
  and renames identifiers. It does not mention string literals, and the anonymiser keeps
  them.
  - 7 pooled test functions contain "Reent" inside a string literal (a SolidiFI artefact).
  - This is a small residual leakage channel for the text models, and the raw-view
    CodeBERT run bounds the effect of leakage.
- **D4c. Second LLM (added, not pre-registered).** The registered C2 model is
  `qwen2.5-coder:7b`. In addition, `llama3.1:8b` was run with the identical prompt,
  view and decoding settings, as a supplementary sensitivity check. It is reported as
  supplementary, and the registered model remains the primary C2 result.

## E5 independent validators

- **D5a. Ledger access.** Each validator process reads the scenario's ledger file itself
  and replays the round with the unmodified `Validator`. The coordinator writes one ledger
  file per scenario (`work/ledger_{scenario}.json`), with the tampered candidate digest in
  scenario 2. Validators do not receive verdict data from the coordinator.
- **D5b. Byzantine behaviour.**
  - Validator processes and keys persist for the whole session, so that replayed
    verdicts are signed by registered keys and the replay check is actually exercised.
  - Byzantine behaviour (always-OK, always-REJECT) is selected per request. The validator
    still replays honestly and records its honest verdict alongside the signed one.
- **D5c. Replay in round 1.** For round 1 there is no earlier round, so the replayed
  verdicts are the honest round-1 verdicts captured in the honest scenario. They are
  rejected as stale because the nonce and scenario differ.
- **D5d. Signed payload.** The protocol lists (run id, round, candidate digest, verdict,
  nonce). The signed payload is a superset:
  - run_id, session, scenario, round, nonce;
  - validator_id, verdict;
  - recomputed and reported hashes, reason.
- **D5e. Timing conditions.** The final E5 run was executed after all training had
  finished, on an idle host (load average 0.06 at start).

- **D5f. Sequential querying; concurrent run added.** The registered coordinator queries
  the four validator processes one after another, so the measured round latency
  (`results/e5`, median 234 ms) is roughly the sum of the four replays.
  - A `--concurrent` option (thread pool, one socket per validator) was added afterwards.
  - Its supplementary run on the same idle host is `results/e5_concurrent`: median
    82 ms, with the same decisions in all 45 scenario-rounds.
  - Both are reported: the sequential run as the registered result, the concurrent run
    as the deployment-relevant latency.

## E6 gateway-class emulation

- **D6a. tree-sitter mount.** `tree_sitter` and `tree_sitter_solidity` are not installed
  in the repository `.venv`. They are mounted read-only from the user-level venv
  (`/home/sannan/.venv`, same Python 3.12 ABI), alongside the repository `.venv`
  site-packages.
- **D6b. Timing conditions.** The final E6 container runs and the host reference run
  were executed on an idle host (load average below 1.2), i5-12400F, 15 GB RAM.
- **D6c. Supplementary breakdown (added).** `scripts/iotj_e6_breakdown.py` splits bound
  inference into the identity check and the forward pass, on the host with 1 thread
  (`results/e6/host_inference_breakdown.json`). It was added after observing that
  latency did not change with CPU count. Not pre-registered.

## E7 live PureChain benchmark

- **D7a. Compiler settings.** The contracts are compiled with solc 0.8.20, optimizer on
  (200 runs), EVM `berlin`, matching `purechainlib`'s own compile settings. solc 0.8.19
  without the optimizer fails on `VulnLifecycle` ("Stack too deep").
- **D7b. Storage bytes are analytic.** Storage bytes per record are computed from the
  number of non-zero 32-byte slots each call writes. They are not measured from state
  diffs.
- **D7c. Prediction-record overwrites (design limitation, reported as a finding).**
  `VulnLifecycle` keys a report by `keccak(contractHash, round)`.
  - The 10 prediction digests came from 7 distinct source files, so 3 `reportVuln` calls
    overwrote earlier entries (gas 85,631 each instead of ~199k).
  - Only 7 of the 10 records persist on chain.
  - A per-function key is required. `src/` was not changed, by constraint.
- **D7d. Fees.** The testnet's gas price is 0, so gas is reported but cost in currency
  is not.

## E8 live end-to-end PureChain (PROTOCOL_E8.md)

The protocol, contract and patch set were hashed before any E8 deployment
(`PROTOCOL_E8.sha256`, recorded 2026-12-08T10:29:46Z).

- **D8a. Gas price fixed at 0.** The RPC endpoint is load-balanced. `eth_gasPrice`
  returned 10 and 0 on alternate calls. Owner-funded role accounts hold no balance, so
  any non-zero price fails.
  - E8b attempt 1 failed with "insufficient funds" (log `logs/e8b_live.log`, partial
    result `results/e8/e8b_20261208T103145Z.json`). That run left the orphan contract
    `0x34c4b18e8caa54C00159943DefEeA22db1E56b01`.
  - Every later transaction sets `gasPrice = 0`. All mined receipts report an
    effective gas price of 0.
- **D8b. Block pinning against lagging nodes.** Nodes behind the load balancer lag one
  another.
  - E8b attempt 2 failed because `estimate_gas` for `submitUpdate` was answered by a
    node that had not yet seen `seal()` ("not sealed"). See `logs/e8b_live_attempt2.log`
    and `results/e8/e8b_20261208T103244Z.json`; that contract was deployed and sealed.
  - Since then, every read and every gas estimate is issued at the highest block seen in
    a receipt, retrying until a node at that height answers.
  - Owner nonces take the maximum of six `pending` queries.
  - Validator requests carry the coordinator's `min_block`.
  - Attempt 3 (`results/e8/e8b_20261208T103845Z.json`, `logs/e8b_live_attempt3.log`) is
    the reported E8b run.
- **D8c. `backend: mock` with ledger and validator injection.** `src/modes.py` refuses
  any non-mock backend for `function_gat_v3`. The reason it gives is that the old
  adapter has a single key, mirror-ledger validators and an off-chain finalize, which
  are exactly the weaknesses E8 removes.
  - E8a attempt 1 set `backend: purechain` and stopped with `UnsupportedModeError`
    before training (`logs/e8acd_live.log`). That run left the orphan contract
    `0xff984d3A3eA9940d3Cd3316cbE3fe92317E00109`, deployed and sealed at block
    2,006,976. Its partial session file is `results/e8/e8acd_20261208T104107Z.json`.
  - The reported run keeps `backend: mock` in the config. `scripts/iotj_live_fl.py`
    then replaces `fl_loop.MockPureChain` with a factory that returns the live-chain
    ledger, and `fl_loop.Validator` with a proxy to the separate validator processes.
  - `src/` is unchanged. The training, aggregation and validator code is the unmodified
    code.
  - The `chain_ledger.json` in the run directory is a mirror of the on-chain state, read
    back after each transaction. The authoritative record is the contract.
- **D8d. Sidecar written after the run.** `E8_LIVE_LEDGER.json` is written after
  `fl_loop.run` returns. Writing it earlier trips `refuse_existing_outputs`.
- **D8e. E8b probe fixture.** In B1, the finding used for probe P8 (duplicate finding) is
  a fixture whose fields are hashes of fixed strings. It cites the finalized round-1
  digest. It is not a model prediction and is not counted in E8c.
- **D8f. Probe placement.** P3 (duplicate update) and P4 (non-aggregator global) are
  sent in B1 before the global is posted. P5, P10 and P9 are sent in B2 before the
  verdicts. The other probes are sent after the verdicts. Each probe is a mined
  transaction with a fixed gas limit of 400,000; a probe matches when its receipt has
  status 0.
- **D8g. Deployment scope (limitations, not deviations).**
  - Everything ran on one host: the coordinator, four validator processes, and one
    shared-filesystem artifact store.
  - The client, aggregator and gateway accounts are distinct accounts, but their keys
    live in the coordinator process.
  - Each validator creates its own key inside its process for each deployment, and the
    owner key is removed from the validator processes' environment.
  - The owner account only deploys and registers. It holds no round role.

## E9 physical edge devices (e9/PROTOCOL_E9.md)

- **D9a. Benchmark script extended after E6.** Two options were added to
  `scripts/iotj_edge_bench.py`:
  - `--records-out` writes the per-function records, which E6 stored only as a joint hash;
  - `--device cuda` adds a GPU path for the exploratory Jetson arm.

  Both default to the E6 behaviour. The pre-change script is SHA-256 `d89cbf3e…413c7`.
  A host re-run with 1 thread and no GPU, after the change, reproduced the E6 records
  hash `eb7edbe496f85e44…` (`e9/reference/x86_host_cpu_t1.json`).
- **D9b. Pre-protocol pilots (exploratory).** Before `PROTOCOL_E9.md` was written:
  - one traced CPU run on the host, which defines the bundle file list;
  - one GPU run on the host's RTX 3050.

  Both are kept in `e9/reference/` and are not device results.
- **D9c. Host dry run of the bundle (functional test, not a result).** The bundle was
  extracted to a scratch directory and run with `run_e9.sh host_bundle_test cpu`
  (threads 1/2/4/6, cooldown 1 s, project venv, tree_sitter via the same PYTHONPATH
  link as D6a). O1–O3 passed for every thread count: records identical, 200/200 same
  predictions, max |dp| = 0. Before this run, the device scripts were fixed to change
  directory to the bundle root, which is three levels above `device/`. The outputs
  stayed in scratch, and `PROTOCOL_E9.sha256` was recorded afterwards.
- **D9d. Pi 5 arm A (2026-12-14).** The device ran Debian 13 (trixie), 64-bit, with the
  active cooler and a 5 A supply (`usb_max_current_enable=1`), Ethernet only, and no
  desktop session. `uv` provided Python **3.12.16**; the host reference used 3.12.3.
  Both satisfy the protocol's "Python 3.12" and all package versions are identical, but
  the patch version differs. No throttling occurred: all 249 `get_throttled` samples were
  `0x0`, and the maximum temperature was 51.6 °C. There were no reruns.
- **D9e. Addendum A (x86 server CPU row).** This row was added after the Pi results were
  known. It is a supporting row only (`PROTOCOL_E9_ADDENDUM_A.md`). Its hashes were
  recorded before any E9 command was run on the server.
- **D9f. Server rows (Addenda A and B, 2026-12-14).**
  - **CPU row:** O1–O3 passed at 1, 2, 4 and 6 threads, with max |dp| = 0. The median
    latency was 82.4–83.9 ms. This contradicts Addendum A's only directional expectation
    (server faster than the Pi): the server is only about 6% faster than the Pi 5
    (87.5–91.3 ms).
  - **GPU row** (shared with the user's training job at 94–100% GPU utilisation): O1–O3
    passed, with max |dp| = 1e-6. The median was 295.9 ms, so the GPU was not faster than
    the server CPU, as Addendum B expected.
  - **After-the-fact diagnostic** (`results/sha_diag_2026-12-14.txt`):
    - The server CPU has no SHA extensions. The identity-check digest costs 22.6 ms per
      inference there, against 6.3 ms on the host and 10.3 ms on the Pi.
    - This explains about 16 ms of the 43 ms gap in bound inference between the server
      and the host.
    - The rest is not explained by this diagnostic. Older per-core performance and
      background load are possible causes, but neither was tested.
  - **Footprint on the server:** the files listed in Addendum A, plus `~/e9_bundle.tar.gz`
    and the two wrapper scripts in `~/e9_bundle`. `/tmp/sha_diag.py` was removed. The
    footprint on the Pi is the same.
- **D9g. Jetson arms not run before submission (2026-12-18).** The Jetson Orin Nano had not
  received approval for network access, so the user decided to submit without it. The
  paper's E9 claims rest on the Pi 5 (arm A, primary) and the server CPU row (Addendum A).
  - **Server GPU row (Addendum B):** exploratory, and not reported in the paper.
  - **Jetson arms A and B:** remain pre-registered and can be run at revision without
    changes to the protocol.
- **D9h. Jetson Orin Nano Super, arms A and B (2026-12-23, after the paper draft of
  2026-12-18).** Network approval arrived after D9g, and both arms were then run under the
  unchanged protocol. Board: Orin Nano Engineering Reference Developer Kit Super, L4T R36.4.4
  (JetPack 6.2.1), Ubuntu 22.04.5, 6 x Cortex-A78AE (sha2 present), 7.6 GB, NVMe.
  MAXN_SUPER (mode 2) and `jetson_clocks` were applied (CPU 1.728 GHz, GPU 1.02 GHz). The
  bundle sha256 and manifest were verified on the device.
  - **Departures from §5 and the setup scripts:**
    1. **Desktop session left open.** The graphical session (`graphical.target`, user on
       :1) stayed open; §5 says "closed if possible". Load before arm A was 0.70/0.36/0.15
       and before arm B 0.26/0.37/0.24, and swap was 865 MB used throughout.
    2. **uv version.** uv was 0.14.0, against 0.13.15 on the Pi and server. Arm A resolved
       the same pins (Python 3.12.16, torch 2.7.1 CPU).
    3. **First GPU setup failed.** The first `setup_jetson_gpu.sh` failed because
       `python3.10-venv` was missing ("ensurepip is not available"). The user installed it
       with sudo. The failed log was kept as `setup_gpu_attempt1.log`, the broken
       `.venv-e9-gpu` was removed, and setup was rerun (OK; torch 2.8.0, CUDA "Orin").
    4. **NumPy pin changed for arm B only.** The Jetson AI Lab torch 2.8.0 wheel is built
       against NumPy 1.x, so with the pinned numpy 2.2.6, `tensor.numpy()` raised
       "Numpy is not available". `src/hashing.py` uses that call, so arm B could not run.
       numpy was set to 1.26.4 in `.venv-e9-gpu` only, after arm A finished; the freeze
       before the change is in `setup_gpu_freeze_before_numpy_fix.txt` on the device, and
       `pip check` was clean. No src/ or script change. The O1/O2 checks below show that
       hashes and predictions were unaffected.
  - **Arm A (CPU), all O1–O3 PASS** (`results_e9_jetson_orin_nano_super_cpu.tar.gz`, sha256
    7ab88faf…0fd6; `compare_jetson_cpu.json`):

    | Threads | Median (ms) | p95 (ms) | Bound inference (ms) | fn/s | RSS (MB) | Replay (ms) |
    |---|---|---|---|---|---|---|
    | 1 | 106.7 | 297.6 | 80.1 | 8.2 | 376 | 171.8 |
    | 2 | 121.8 | 310.8 | 94.1 | 7.3 | 374 | 183.2 |
    | 4 | 112.7 | 303.2 | 85.7 | 7.9 | 374 | 178.9 |
    | 6 | 110.8 | 297.0 | 83.8 | 7.8 | 372 | 176.3 |

    - Predictions: 200/200 the same class, max |dp| 1e-6.
    - Threads changed the median by up to 14%, against ≤4% on the Pi and server. Not
      investigated; the desktop session is a possible contributor.
  - **Arm B (GPU, exploratory), O1–O3 PASS** (`results_e9_jetson_orin_nano_super_gpu.tar.gz`,
    sha256 f62901e2…9ba1; `compare_jetson_gpu.json`):
    - 6 threads, cuda: median 217.3 ms, p95 380.8 ms, bound inference 185.8 ms, 4.3 fn/s,
      RSS 964 MB, replay 218.2 ms; max |dp| 1e-6.
    - Mean GR3D load was only 1.9%. On these small graphs the GPU path is dominated by
      launch and transfer overhead, and it is about 2x slower than the CPU.
  - **O5/O6** (`power_jetson_{cpu,gpu}.json`, from `tegrastats` at 500 ms):
    - **How energy was computed.** Energy per function = mean VDD_IN in the run window /
      throughput. The window includes model load and warm-up.
    - **Temperature.** Maximum Tj was 50.1 °C (arm A) and 49.6 °C (arm B); no throttling
      was observed.
    - **Arm A power.** Idle (cooldown) VDD_IN was 6.64 W, high because of `jetson_clocks`
      and the open desktop. Run mean was 7.73–7.79 W, which gives 0.94–1.05 J per function
      in total, or 135–149 mJ above idle.
    - **Arm B power.** Run mean was 7.70 W, which gives 1.78 J per function. Arm B has no
      cooldown window, so there is no idle baseline for it.
  - **D9g is superseded for the Jetson.** These runs took place after the paper text of
    2026-12-18 was drafted, and that text does not include them.

## E10 validators on separate physical hosts (e10/PROTOCOL_E10.md)

- **D10a. Pre-protocol dry runs (functional tests, not results).** Two dry runs took place
  before `PROTOCOL_E10.sha256` was recorded, with all four validators on the WSL host:
  - sequential, rounds 1–2;
  - concurrent, round 1.

  Both gave `ALL_AS_EXPECTED`. Their outputs are in the session scratch space and are not
  reported.
- **D10b. Receive path fixed before hashing.** The first dry run's 64 MiB probe reached
  only 58 MB/s. The cause was the quadratic `recv_exact` buffer in the E5 framing.
  `iotj_validators_net.py` received a `recv_bytes()` helper, which preallocates the buffer
  and uses `recv_into`. The fix was made before hashing, so the hashed net script
  (14f11449…) includes it. `iotj_validators.py` is unchanged.
- **D10c. Desktop validator launcher.** The host's system Python has `cryptography` but
  no `torch_geometric`, and the project `.venv` has the opposite. `run_with_crypto.py`
  appends `/usr/lib/python3/dist-packages` after the `.venv` site-packages and runs the
  validator. Nothing was installed. The launcher is in the hash file.
- **D10d. Manifest self-entry.** The line in `e10_bundle.MANIFEST.sha256` for the manifest
  itself is invalid, because the manifest was being written while it was hashed. The
  other 40 lines verify. This is stated in the protocol.
- **D10e. Driver script hashed after the protocol.** `e10/e10_run.sh` was written after
  `PROTOCOL_E10.sha256` was recorded, and before either run.
  - It only automates §2 of the protocol: record loads, start the validators, collect the
    hello files, run the coordinator, check that the validators exit.
  - Its SHA-256 is 1c3c0555…7eaed7854. `scripts/iotj_e10_analyze.py`
    (5ffb60fa…c1cdc7) was written after both runs.
  - Before each run, the hashed files were checked with `sha256sum -c` and all matched.
- **D10f. Hosts.** All four validators ran single-threaded (`threads=1`):

  | Validator | Host | CPU | Python | Torch |
  |---|---|---|---|---|
  | validator_00 | Raspberry Pi 5 | aarch64 | 3.12.16 | 2.7.1+cpu |
  | validator_01 | Jetson Orin Nano Super, CPU only | aarch64 | 3.12.16 | 2.7.1+cpu |
  | validator_02 | Shared server | x86_64 | 3.12.16 | 2.7.1+cu126 (CPU replay) |
  | validator_03 | WSL desktop, on the coordinator host (loopback) | x86_64 | 3.12.3 | 2.7.1+cu118 |

  - Load before run S (load1): coordinator 0.63, Pi 0.30, Jetson 0.04, server 1.70.
  - Load before run C: coordinator 0.61, Pi 0.06, Jetson 0.09, server 1.77.
  - The postpone rule was not triggered. Each mode ran once, with no reruns.
- **D10g. Results** (`results/e10/{sequential,concurrent}`, `results/e10/analysis.json`):
  - **N1 and N2 pass in both runs.**
    - N1: 45/45 scenario-rounds as expected.
    - N2: the honest replay gave OK (`hash_match`) in 5/5 rounds on every one of the four
      hosts.
    - In every scenario, the honest verdicts agreed across x86 and aarch64.
  - **Each request carried 17,789,802 bytes in 6 files** (3 client `.pt` files and 3
    meta files). That is 3.20 GB per run.
  - **N3 medians**, given as run S / run C:

    | Host | Ping (ms) | Probe (MB/s) | Network per request (s) | Replay (s) |
    |---|---|---|---|---|
    | Pi 5 | 0.28 | 108 | 0.156 / 0.403 | 0.143 / 0.144 |
    | Jetson | 0.28 | 108 | 0.163 / 0.411 | 0.178 / 0.178 |
    | Server | 0.30 | 96 | 0.173 / 0.472 | 0.130 / 0.132 |
    | Desktop | 0.05 | 834 | 0.021 / 0.025 | 0.061 / 0.067 |

  - **Honest-round latency.** Run S: median 1.08 s (max 1.19 s). Run C: median 0.63 s
    (max 0.65 s). Over all scenarios in run C, the maximum was 0.80 s.
  - **Wall time.** 51.8 s for run S and 32.0 s for run C.
  - **Against the stated expectations:**
    - Run C's round latency was below 1 s, as expected.
    - Network time per request was within 0.15–0.4 s in run S. In run C it was slightly
      above the range: 0.40–0.47 s.
    - Cause of the run C overrun: the three remote transfers share the coordinator's
      single gigabit uplink. 3 × 17.8 MB at about 110 MB/s is about 0.48 s.
    - In run C, transfer, not replay, dominates the round.

## E11 client poisoning and Multi-Krum (e11/PROTOCOL_E11.md)

- **D11a. Pre-protocol functional dry run (not a result).** Before
  `PROTOCOL_E11.sha256` was recorded (2026-12-23T18:13:49Z), one run was made:
  - Configuration: fold 0, `krum_noise`, renamed `dry_e11_f0_krum_noise`, output to the
    session scratch space.
  - It was stopped by hand after stage 1, which took 45.7 s.
  - What it showed: Multi-Krum selected clients 01–04, so the attacker client_00 and
    client_05 got weight 0. All four validators gave OK with `hash_match` and
    `weights=derived`, and the stage was installed.
  - This confirms that the v3 path accepts Multi-Krum end to end. The run is not
    reported.

- **D11c (analysis script written after the hash).** `scripts/iotj_e11_analyze.py` was
  written after `PROTOCOL_E11.sha256` was recorded, before any E11 evaluation. Two changes
  were made to it after 15 of 40 runs, before any prediction file existed:
  - P5 now groups wall time per arm (`rule_attack`) and per rule. It had grouped by rule
    only.
  - An `E11_ANALYSIS_OUT` override, used for one test run on partial results that was
    written to the session scratch space (not a result).
  - `scripts/iotj_evaluate.py` was tested once on f0 fedavg_none, also into scratch space.
    The reported predictions come from a single evaluation of all 40 runs
    (`logs/e11/evaluate.log`).
- **D11d (results, reported as they are).** 40/40 runs completed rc=0; no validator
  rejection; no rerun. Pooled test set n = 962 (61 vulnerable).
  - **P1.** All 200 stages finalized with 4/4 OK verdicts, including the 75 attacked FedAvg
    stages, as expected.
  - **P2.** 1,200/1,200 ledger update hashes recomputed from the stored artifacts; every
    posted global binds the committed update hashes. client_00's update norm, relative to
    the median of the other clients: noise 397x (FedAvg) and 605x (Krum), largest in
    25/25 stages; label_flip 1.19x/1.36x, largest in 18/25 and 21/25; sign_flip 0.98x/1.00x,
    largest in 1/25 (indistinguishable from honest by norm).
  - **P3 (Krum, attacker weight 0 in the validator-recomputed weights).** noise 25/25,
    label_flip 25/25, sign_flip 22/25. Without an attack, honest client_00 was excluded
    in 9/25 stages (base rate 2/6 of 25 = 8.3) and client_04 in 15/25. Four of six
    updates were selected in every stage.
  - **P4 (pooled macro-F1, 95% cluster-bootstrap CI).**
    | Attack | FedAvg | Krum |
    |---|---|---|
    | none | 0.712 [0.579, 0.813] | 0.704 [0.570, 0.803] |
    | sign_flip | 0.720 [0.604, 0.809] | 0.701 [0.567, 0.799] |
    | noise | 0.108 [0.067, 0.164] | 0.700 [0.568, 0.803] |
    | label_flip | 0.634 [0.499, 0.734] | 0.704 [0.571, 0.802] |
    - Attack − none, FedAvg: sign_flip +0.008 [−0.060, 0.092]; noise −0.604
      [−0.716, −0.458] (resolved); label_flip −0.078 [−0.132, −0.035] (resolved). Clean FPR
      rose by 0.010, 0.798 and 0.030 (all resolved).
    - Attack − none, Krum: all within ±0.004 macro-F1, none resolved.
    - Krum − FedAvg: none −0.008 [−0.036, 0.012]; sign_flip −0.020 [−0.103, 0.048];
      noise +0.592 (resolved); label_flip +0.070 [0.026, 0.125] (resolved). Under sign_flip
      and label_flip, Krum had lower binary vulnerable recall (−0.066, resolved) and lower
      clean FPR than FedAvg.
    - fedavg_noise collapsed in every fold to a single predicted class for all test
      functions (fold 0 arithmetic, 1–2 reentrancy, 3 clean, 4 timestamp). Fold 3's test
      accuracy of 0.934 is the share of clean functions, not a working model.
  - **Against the expectations:** P1, P2 and the noise expectations held. sign_flip
    exclusion (22/25) met the ≥20/25 expectation. label_flip, stated as unclear, was
    excluded in 25/25 stages. sign_flip did not resolve a macro-F1 change under FedAvg, as
    expected; label_flip did (−0.078). krum_none was not resolved as lower than fedavg_none.
  - **P5.** Median wall time per run 349 s (FedAvg none) and 351 s (Krum none); the fold-0
    runs overlapping E12 took up to 799 s (D11b). Krum aggregation time is not
    instrumented.

## E12 IoT-application contract case study

- **D12a (crash before any output, fixed and rerun once per PROTOCOL_E12 §6).** The first run
  (2026-12-24 ~03:23 KST) crashed on the first function: `graph_forward` returns
  `(logits, aux)`, and the script indexed the tuple instead of the logits. No result file had
  been written (results/e12/ was empty). Fix: `lg, _ = graph_forward(model, b); lg = lg[0]`,
  the same unpacking as iotj_evaluate.py. The hashed sha of scripts/iotj_e12_run.py in
  PROTOCOL_E12.sha256 is therefore of the pre-fix file; the fixed file's sha256 is
  19622b472edb3d23bb88607ddff71be03fd37113c2c67670a51cd981209451e5. Nothing else changed.
- **D12b (results, reported as they are).** Rerun completed rc=0 (2026-12-24, ~03:24–03:35:21 KST; corrected from ~03:38–03:56
  KST). 69 files / 22 repositories; 580 functions with a body built, 34 without a body,
  0 build failures. Model majority vote: 579 clean, 1 reentrancy (SuperChat.donate, 3/5
  folds); 575/580 unanimous; 5 functions had at least one non-clean fold vote. The
  pre-registered expectation of "many arithmetic flags on ≥0.8 contracts" was **wrong**: the
  models flagged no arithmetic by majority; only 2 functions received a single arithmetic
  vote (Access_Control_Protocol.setState, masterSLEC.unregister), and two others received
  timestamp votes from 2 and 1 folds (DutchAuction.calcTokenPrice, PeerEnergy._getIterationIndex).
  Slither compiled 18/69 files
  (163 functions); the other 51 fail on unresolved package or URL imports or version
  mismatch, and per §3 nothing was installed to fix that. Slither flagged 12 functions for
  reentrancy (11 of the 14 reentrancy findings are `reentrancy-unlimited-gas`, Informational;
  the other 3 are reentrancy-events/benign, Low, all in BBRAC.accessControl) and 13 for
  timestamp. Manual review (21 functions, unblinded, by the AI assistant, §5 criteria):
  model reentrancy flag 0/1 plausible; Slither reentrancy 7/12 plausible, all low impact
  (2300-gas transfer, or a call to the system's own contract); Slither timestamp 13/13
  plausible, all deadline checks with seconds of skew. The models predicted clean on all 7
  Slither-plausible reentrancy patterns and on all 13 timestamp patterns.
  Inference time (494 s for 580 functions × 5 models) ran concurrently with three E11
  training runs and is not used as a latency figure.
- **D11b (E11 wall time affected by E12).** E12 ran on the host from ~03:24 to 03:35:21 KST (corrected; first written as ~03:38–~03:56),
  concurrently with E11 runs f0 fedavg_label_flip, krum_none and krum_sign_flip
  (~765–800 s versus ~480–580 s for the first three runs). P5 wall times for those runs are
  inflated by host contention; they will be reported with that note. No other effect:
  training is deterministic given the config and the run outputs are not timing-dependent.
- **D12c (repository citation).** §1 of the protocol says that the paper cites the
  repositories. Listing 22 repositories as bibliography entries would take about a third of
  a page, so the paper names the application domains and refers to the released corpus
  manifest, which records the repository, commit, path and SHA-256 of each file. The
  repositories are listed in `e12/select.sh` and `e12/corpus_manifest.json`.
