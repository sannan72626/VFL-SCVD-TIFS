# PROTOCOL E9: per-function pipeline on physical edge devices

Status: **pre-registered**, written 2026-12-09, before any device measurement. The file
hashes are in `PROTOCOL_E9.sha256`. Departures go to `iotj_experiments/DEVIATIONS.md`
under "E9", numbered D9a, D9b, and so on.

## 1. Purpose

E6 measured the per-function detection pipeline under Docker CPU and memory limits on an
x86 host, and the paper reports that as emulation. E9 repeats the same measurement on
two physical devices:
- a Raspberry Pi (model as available; Pi 5 preferred);
- an NVIDIA Jetson Orin Nano Super Developer Kit.

E9 answers three questions:
1. Do the predictions and the replay verdict carry over from x86 to ARM unchanged?
2. What do latency, throughput, memory and replay cost on real gateway-class hardware?
3. (Exploratory) What does the Jetson GPU change?

## 2. What is held fixed (identical to E6)

- **Script:** `scripts/iotj_edge_bench.py`, `run` command.
  - Two options were added for E9: `--records-out` and `--device`. Both default to the
    E6 behaviour; see D9a.
  - The x86 reference run after the change reproduces the E6 records hash
    `eb7edbe496f85e44…`.
- **Sample:** `iotj_experiments/e6/sample.json`, 200 functions from the CV fold-0 test
  set, seed 20261208.
- **Model:** run directory `iotj_experiments/runs/cv/iotj_cv_f0_s20261124_fedavg`, final
  stage model.
- **Replay:** round 5, with `--replay-round 5 --replay-repeats 5`.
- **Repeats:** `--repeats 1`, batch size 1.
- **Pipeline per function:**
  1. read the source;
  2. tree-sitter parse;
  3. build the FunctionGATv3 graph;
  4. check the model-input hash;
  5. run bound inference, with identity checks on entry and exit;
  6. build the prediction record and compute its SHA-256.
- **No** network, ledger, or key: `PURECHAIN_PRIVATE_KEY` is unset by the run script.

## 3. Bundle

`scripts/iotj_e9_make_bundle.py` builds `e9_bundle.tar.gz`. The bundle contains:
- the files that the traced x86 reference run opened
  (`reference/file_trace_cpu.json`): the sample, 26 Solidity sources, the run
  directory's config, final checkpoint and sidecar, the round-5 client artifacts and the
  ledger;
- all `src/*.py`;
- the device scripts, the comparison script, the x86 reference records, and this
  protocol.

The bundle builder refuses to include `fltrust_root` files, training splits, or key files.
`MANIFEST.sha256` lists every file's hash.

## 4. Arms

| Arm | Devices | Python / torch | Role |
|---|---|---|---|
| **A (CPU)** | Pi and Jetson | Python 3.12 via `uv`, with the exact E6 versions (`iotj_experiments/e9/device/requirements-cpu.txt`: torch 2.7.1 CPU, torch_geometric 2.6.1, numpy 2.2.6, PyYAML 6.0.2, tree-sitter 0.25.2, tree-sitter-solidity 1.2.13) | **Primary.** Directly comparable with E6 and with each other. |
| **B (GPU)** | Jetson only | System Python 3.10 (JetPack 6) and a CUDA build of torch from the Jetson AI Lab index (`iotj_experiments/e9/device/setup_jetson_gpu.sh`; default torch 2.8.0) | **Exploratory.** Torch version and Python differ from E6. |

- **Python 3.10 compatibility.** The modules arm B imports were checked statically for
  syntax and APIs from Python 3.11 and later; none were found. If arm B still fails on
  Python 3.10, that is a deviation, not a reason to change `src/`.
- **x86 GPU pilot (before this protocol, exploratory).** One host run on an RTX 3050
  (`reference/x86_host_cuda_pilot*.json`) gave 200/200 predictions equal to the CPU
  reference, with a maximum |Δp| of 1.0e-6 and 195/200 identical record hashes. It was
  slower than CPU (median 109 ms vs 33 ms), because the identity check copies the
  1.46M-parameter state to the CPU twice per inference.

## 5. Procedure on each device

1. **Device settings.**
   - **Pi:** official power supply and an active cooler; 64-bit OS; default CPU
     governor (recorded).
   - **Jetson:** JetPack 6.2; power mode **MAXN SUPER** (`sudo nvpmodel -m <MAXN SUPER
     id>`), then `sudo jetson_clocks`. Record `nvpmodel -q`.
   - **Both:** no other user workload; desktop session closed if possible; wired or no
     network.
2. **Setup.** Run `bash iotj_experiments/e9/device/setup_cpu.sh`; on the Jetson, also run
   `bash iotj_experiments/e9/device/setup_jetson_gpu.sh`.
3. **Run.**
   - `bash iotj_experiments/e9/device/run_e9.sh <LABEL> cpu`. Threads 1, 2 and 4, plus 6 if the device has
     6 or more cores. 60 s cooldown between settings.
   - Jetson only: `bash iotj_experiments/e9/device/run_e9.sh <LABEL> gpu`.
   - The script records system information, thermal snapshots before and after each
     setting, and a background log (`vcgencmd` every 1 s on the Pi; `tegrastats` every
     500 ms on the Jetson).
4. **Throttling rule (Pi).**
   - If any `get_throttled` value other than `0x0` appears during a setting, that result
     is kept and flagged.
   - One rerun of that setting is allowed, after a 5-minute cooldown, with its result
     file moved aside first.
   - Both results are reported.
5. **No silent reruns.** Failed or repeated runs are kept and recorded as deviations.
6. **Return of results.** Copy `results_e9_<LABEL>_<arm>.tar.gz` to
   `iotj_experiments/e9/results/` on the host.

## 6. Outcomes and expectations (fixed before measurement)

| ID | Outcome | Expectation and rationale |
|---|---|---|
| O1 | Model-input hash mismatches | **0 on every run.** Graph construction runs in Python (integer, string and IEEE-754 double operations, with no BLAS), which gives the same result on both architectures. The hash covers the input tensors that the parser and graph builder produce. |
| O2 | Predictions against the x86 CPU reference | **Same class for 200/200, and max \|Δp\| ≤ 1e-4.** ARM and x86 BLAS kernels may differ in the last bits. Record-hash identity is **reported but not required**: probabilities are rounded to 6 decimals, so a last-bit difference can change a record hash, as the x86 GPU pilot showed for 5 of 200 records. |
| O3 | Replay verdict for round 5 | **OK:hash_match.** FedAvg here is an element-wise float32 multiply followed by a separate add. Each operation is correctly rounded under IEEE 754 on both architectures, so the aggregate should be bit-identical. A mismatch would be reported as a finding about validators on mixed hardware, and the code would not be changed. |
| O4 | Per-function median and p95 latency, stage breakdown, throughput, model load time, peak RSS, replay median | **Descriptive; no threshold.** Compared with E6 Docker runs at the same thread count. |
| O5 | Thermal state | Reported per setting (Pi throttle flags; Jetson temperatures). |
| O6 | Power (exploratory) | Jetson: mean VDD_IN from `tegrastats` during each run window, giving energy per function. Pi: only if an external USB-C meter is used, read manually. |

**Analysis.** `python3 scripts/iotj_e9_compare.py iotj_experiments/e9/results/<LABEL> ...
--out iotj_experiments/e9/results/summary.json` checks O1–O3 and tabulates O4.

## 7. What may enter the paper

- **Section IV-J and Table VII (top):** the arm-A medians and p95s for each device, labelled
  as physical-device measurements. The current sentence on emulation-only results would be
  revised accordingly.
- **Arm B:** as a supplementary sentence, marked exploratory.
- **O1–O3:** reported as stated, including any failure.
- **Not claimed:** a production IoT gateway workload, network or ledger latency on the
  device, or energy figures for the Pi without a meter.
