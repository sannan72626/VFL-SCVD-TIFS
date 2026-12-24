# E9 Addendum B: x86 server GPU row

Dated 2026-12-14. Requested by the user during the Addendum A server CPU run.

When this addendum was written, the server CPU results for 1 and 2 threads were already
known: medians of 82.5 and 82.4 ms. No GPU command had been run on the server.
`PROTOCOL_E9.md` and Addendum A apply unless stated below.

## B1. Purpose

Measure the same workload on a server-class GPU (RTX 3090). This gives the GPU
counterpart of the Addendum A CPU row.

## B2. Setup

- **Machine and bundle:** the same as Addendum A (`digiserver`; bundle SHA-256
  `8a1335bf…04b8`).
- **Python environment:** the existing `.venv-e9`, built by the unchanged `setup_cpu.sh`.
  - On x86_64 it contains the PyPI build of torch 2.7.1 for CUDA 12.6.
  - `torch.cuda.is_available()` returned True during setup.
  - So the torch, Python and package versions are identical to the CPU row. Only the
    device differs.
- **Run command:** the unchanged `run_e9.sh` in its `gpu` mode, with
  `E9_PY=.venv-e9/bin/python`:
  - label `server_i9_10980xe`;
  - `--device cuda`;
  - threads = `nproc` (36), as the script fixes for the GPU arm.
- **Order:** the GPU run starts only after the Addendum A CPU run has finished. The two
  never overlap.

## B3. Shared GPU

- **Known contention:** another process (the user's own training job) already uses the
  RTX 3090, at about 81% utilisation and 4.6 GB.
- **No waiting or stopping:** the run neither waits for that job nor stops it.
- **Recorded before and after:** `nvidia-smi` (overall and per process), `uptime` and the
  top CPU processes, in `server_load_before_gpu.txt` and `server_load_after_gpu.txt`.
- **Postpone rule:** the 1-minute load rule from Addendum A applies (postpone if above 18).
  There is no GPU-utilisation postpone rule, because the contention is known in advance.

## B4. Role, outcomes, reporting

- **Role:** exploratory, labelled "shared x86 server GPU (concurrent training job)".
- **O1–O3:** pass/fail as in `PROTOCOL_E9.md` §6. The GPU tolerance is the same as for the
  x86 GPU pilot: same prediction for all 200 functions and max |Δp| ≤ 1e-4. Record hashes
  are reported but may differ, as in the pilot (195/200 identical).
- **Latency:** reported as measured.
  - **Expectation:** not faster than the server CPU row. Grounds: in the x86 pilot the GPU
    was slower than the CPU (109 ms vs 33 ms), because the identity check copies the
    1.46M-parameter state to the CPU twice per inference; the GPU here is also shared.
- **No silent reruns.**
