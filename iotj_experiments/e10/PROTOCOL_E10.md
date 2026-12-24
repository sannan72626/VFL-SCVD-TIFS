# E10: validators on separate physical hosts (fixed before execution)

Written 2026-12-24, before any E10 run on the devices. Hashes are in `PROTOCOL_E10.sha256`.
This answers the expected reviewer comment that every E5/E8 process ran on one host.

## 1. Question

Does the 3-of-4 validator quorum still behave as specified when the four validators are
on four different machines, with different CPU architectures, operating systems and
Python builds, and receive the round's artifacts over a real network? What do the network
transfer and the round latency cost?

## 2. Setup

**Code.** `scripts/iotj_validators_net.py` runs the unchanged coordinator `main()` of
`scripts/iotj_validators.py` (E5). It uses the same nine scenarios, admission rules
(registered key, valid Ed25519 signature, session/nonce/round/candidate binding, no
duplicates) and the same 3-of-4 tally on a `MockPureChain`. It replaces only the local
process class with `RemoteProc`. The validator code path is the unmodified
`src.validator.Validator.verify_round`. No src/ change. `PURECHAIN_PRIVATE_KEY` is not
used.

**Transport.**
- **Validator process.** Each validator is one long-lived process on its host, started
  over SSH. It listens on TCP port 47110 (the desktop validator on loopback port 47113)
  and accepts one connection, from the coordinator's address only.
- **Keys and registration.** Each validator generates its Ed25519 key in memory; the key
  never leaves the process. The public key is copied over SSH, an authenticated channel
  standing in for on-chain registration, into `hosts.json`. On connection, the validator
  must sign a fresh 32-byte challenge with that key.
- **Per request.** The coordinator sends the scenario's ledger entries and all of the
  round's artifact files (3 client states of 5.93 MB and 3 metadata files, about 17.8 MB),
  as a shared artifact store would serve them. The validator writes them to a fresh local
  directory, replays the round there, and then deletes the directory.
- **Link probe.** When connecting, the coordinator records 20 small round trips and one
  64 MiB transfer per validator.

**Hosts** (one validator thread each, `torch.set_num_threads(1)`, as in E5):

| Validator | Host | Address | Environment |
|---|---|---|---|
| validator_00 | Raspberry Pi 5, 8 GB (Debian 13, aarch64) | 192.168.64.149 | `~/e10_bundle/.venv-e10`: Python 3.12.16, torch 2.7.1+cpu |
| validator_01 | Jetson Orin Nano Super, CPU (Ubuntu 22.04, aarch64), MAXN_SUPER | 192.168.64.141 | same versions |
| validator_02 | x86 server i9-10980XE (shared machine, another subnet) | 192.168.68.131 | Python 3.12.16, torch 2.7.1+cu126, run on CPU |
| validator_03 | desktop i5-12400F, WSL2, same machine as the coordinator | 127.0.0.1 | project `.venv` (Python 3.12.3, torch 2.7.1+cu118) plus the system cryptography 41.0.7, through `iotj_experiments/e10/run_with_crypto.py` |

- **Packages.** All hosts use cryptography 41.0.7, torch_geometric 2.6.1 and numpy 2.2.6.
- **Network.** The devices are on a gigabit switch, and the server is on another subnet of
  the same local network. The coordinator runs in WSL2 on the desktop, behind NAT, and the devices
  see it as 192.168.63.144.
- **Bundle.** The device bundle is `iotj_experiments/e10/e10_bundle.tar.gz`. Its manifest
  lists 41 files, and the manifest's line for itself is invalid because the manifest was
  being written when that hash was taken. The other 40 files were verified on each device.

**Input.** Rounds 1–5 of `iotj_experiments/runs/cv/iotj_cv_f0_s20261124_fedavg`, read-only,
the same run as E5.

**Runs.** Two runs, each with a fresh set of validator processes and keys:
1. **S:** validators queried one after another (E5's default).
2. **C:** queried concurrently (`--concurrent`).

S runs first. Outputs go to `iotj_experiments/results/e10/{sequential,concurrent}/` and
include `summary.json`, `verdicts.jsonl`, `transfer.jsonl`, `link.jsonl`, `registry.json`,
`hosts.json` and `wall.json`. Each host's load average is recorded before each run.

**Postpone rule.** If the server's 1-minute load exceeds 18, or any device's exceeds 2,
wait until it is lower, as in E9 Addendum A.

## 3. Outcomes

| ID | Outcome | Pass criterion |
|---|---|---|
| N1 (primary) | Quorum decisions | In each run, all 45 scenario-rounds (9 scenarios x 5 rounds) give the finalization outcome expected in E5 (`ALL_AS_EXPECTED`). |
| N2 | Cross-host replay determinism | In the honest scenario, all 4 validators' own replays give `OK` (recomputed digest equal to the recorded candidate) in all 5 rounds: 20/20 per run. |
| N3 | Cost (descriptive) | Per validator: ping RTT, 64 MiB throughput, network time per request (`rtt - server_sec`), replay time. Per round: latency (median and range), S against C. Bytes sent per validator per round. |

**Expectations, stated before the run.**
- N1 and N2 pass. E9 already reproduced replay digests on ARM.
- In run C, round latency is below 1 s. It is bounded by the slowest validator, which E9
  suggests is the Pi or the Jetson.
- Network time is about 0.15–0.4 s per request at gigabit speed. Throughput through WSL2
  NAT may be below line rate.

## 4. Failure handling

- **Failed run.** If a validator process crashes or disconnects, the run is reported as
  failed with its log.
- **Rerun.** A rerun is allowed once, only after the cause is recorded in
  `iotj_experiments/DEVIATIONS.md` (section E10). No silent reruns.
- **Failed outcomes.** A failure of N1 or N2 is reported as such.

## 5. What may enter the paper

- N1, N2 and the N3 medians, in a short paragraph in the validator section, possibly with
  one table row.
- **Not claimed:** wide-area latency, on-chain verdict cost (E8 covers that), artifact
  unavailability or network faults, or clients and aggregator on separate hosts.
