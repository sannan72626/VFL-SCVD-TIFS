# E9 Addendum A: x86 server CPU row

Dated 2026-12-14. This addendum was written after arm A had finished on the Raspberry Pi 5,
so those results were already known. It was written before any E9 command was run on the
server. Everything in `PROTOCOL_E9.md` still applies unless stated below.

## A1. Purpose

Add a server-class CPU row, so that Table VII covers the range from a small board to a
server. The bundle, sample, checkpoint and replay are the same as in arms A and B.

## A2. Machine

- **Host:** `digiserver`, Ubuntu 20.04.6, x86_64.
- **CPU and memory:** Intel Core i9-10980XE (18 cores / 36 threads), 251 GB RAM.
- **GPU:** an RTX 3090 is present but is **not used**.
- **Shared machine:** when this addendum was written, another user's job held the GPU at
  81% utilisation, and the 1-minute load average was about 2.1. This background load is
  outside our control.

## A3. Arm and procedure

- **Arm A (CPU) only.**
- **Unchanged:** the bundle (`e9_bundle.tar.gz`, SHA-256 `8a1335bf…04b8`), `setup_cpu.sh`
  and `run_e9.sh`.
- **Label:** `server_i9_10980xe`.
- **Thread counts:** 1, 2, 4 and 6, by the existing `run_e9.sh` rule (6 is added when
  `nproc` ≥ 6). The cooldown is 60 s.
- **torch build:** on x86_64, `torch==2.7.1` from PyPI is the CUDA 12.6 build. `run_e9.sh`
  hides the GPU (`CUDA_VISIBLE_DEVICES=`), so inference runs on the CPU. This is recorded,
  not changed. The E6 host reference also used a CUDA build of torch (cu118) on the CPU.
- **Installation footprint:**
  - `uv` is installed with `UV_NO_MODIFY_PATH=1`, so no shell profile is edited.
  - Files go only under `~/e9_bundle`, `~/.local/bin/uv`, `~/.local/share/uv` and
    `~/.cache/uv`.
  - They are removed afterwards only if the user asks.
- **Background load:**
  - **Recorded before and after:** `uptime`, `nvidia-smi` and the top CPU processes are
    saved immediately before and after the run (`server_load_before.txt` and
    `server_load_after.txt`, next to the results).
  - **Postpone rule:** if the 1-minute load average just before the run is above 18 (half
    the logical CPUs), the run is postponed and the postponement recorded.

## A4. Role, outcomes, reporting

- **Role:** a supporting context row, labelled "shared x86 server; background load
  recorded". It is not a primary result.
- **Outcomes:**
  - **O1–O3:** pass/fail rules and thresholds as in `PROTOCOL_E9.md` §6.
  - **Latency, throughput and memory:** reported as measured.
  - **Only directional expectation:** a lower median latency than the Pi 5 at each thread
    count.
- **Reporting:** the row may appear in Table VII with the label above. If O1–O3 fail, the
  failure is reported. No silent reruns (§5.5 applies).
