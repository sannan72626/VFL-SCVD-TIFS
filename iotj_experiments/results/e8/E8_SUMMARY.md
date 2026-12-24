# E8 summary: live end-to-end PureChain (PROTOCOL_E8.md)

- **Network:** PureChain test network, chain ID 900520900520.
- **Contract:** `FLAuditRegistry.sol`, source SHA-256 `f93bf37d…dab27`; solc 0.8.20, 11,788-byte bytecode.
- **Pre-registration:** protocol, contract and patches hashed before any deployment (`PROTOCOL_E8.sha256`).
- **Deviations:** D8a–D8g in `iotj_experiments/DEVIATIONS.md`.

## Result files

| Part | Result file | Log |
|---|---|---|
| E8b | `e8b_20261208T103845Z.json` | `logs/e8b_live_attempt3.log` |
| E8a, E8c, E8d | `e8acd_20261208T104238Z.json` | `logs/e8acd_live_attempt2.log` |
| E8e | `e8e_20261208T104948Z.json` | `logs/e8e_live.log` (run without the key in the environment) |

Failed attempts, kept and not reported as results:
- `e8b_20261208T103145Z.json` (D8a);
- `e8b_20261208T103244Z.json` (D8b);
- `e8acd_20261208T104107Z.json` (D8c).

## E8b: adversarial scenarios. 16/16 matched.

Six fresh deployments, blocks 2,006,710–2,006,958. Each replays round 1 of `iotj_seed20261201_fedavg` with V=4 and q=3.

| ID | Setting | Expected | Observed |
|---|---|---|---|
| B1 | honest | FINALIZED | FINALIZED on real digest (3 counted OK) |
| B2 | tampered digest posted | REJECTED | REJECTED (2 REJECT) |
| B3 | tampered digest, one validator always OK | REJECTED | REJECTED (ok 1, rej 2) |
| B4 | honest digest, one validator always REJECT | FINALIZED | FINALIZED (ok 3, rej 1) |
| B5 | tampered digest, three validators always OK | FINALIZED on tampered digest (threat-model bound) | FINALIZED on tampered digest |
| B6 | one byte changed in client_01 artifact | REJECTED | REJECTED; all 4 validators reported `client_hash_mismatch:client_01` |

All 10 probes were mined and reverted (receipt status 0) with the intended revert reason:

| Probe | Revert reason |
|---|---|
| P1 | not validator |
| P2 | duplicate verdict |
| P3 | duplicate update |
| P4 | not aggregator |
| P5 | reported != posted |
| P6 | sealed |
| P7 | model not finalized |
| P8 | duplicate finding |
| P9 | previous round not finalized |
| P10 | OK requires recomputed == posted |

## E8a: live five-round FedAvg training

Setup:
- Seed 20261201, frozen split, 3 clients.
- Contract `0x3D0f086DFeE2b08c3e1509926f1b583bE6CFCe94`, blocks 2,007,014–2,007,405.
- The unmodified training, aggregation and validator code ran, with the ledger and validators injected (D8c).

Results:
- **a1 passed.** All 5 rounds were FINALIZED on chain, and each was installed only after finalization.
- **a2 passed.** All 5 accepted digests equal the mock-ledger run's digests: efb7f0c1…, e5351ac7…, 5b278b7f…, 7477cb4c…, a4d3a6bd….
- **a3 (overhead):**
  - Round wall time was 49.5–54.7 s, of which 12.3–14.1 s were chain transactions. Each round sent 8 transactions in sequence: 3 updates, 1 global and 4 verdicts.
  - All 20 verdicts were OK and mined. On every round the 4th verdict arrived after finalization and was not counted.
  - Validator chain read: median 0.052 s. Replay: median 0.063 s.

## E8c: findings on chain

- The gateway assessed the 201 test functions with the installed round-5 model in 8.95 s.
- Predictions: 194 clean, 5 reentrancy, 2 arithmetic. That gave 7 findings.
- **c1 passed:** 7 published and 7 distinct on chain, one per function (no key collision).
- **c2:** 7 of 7 findings reached VERIFIED by validator reproduction, with 21 `confirmFinding` transactions (3 each) and 0 mismatches.
- 2 of the 7 findings are false positives on label-0 functions (`odds_and_evens.sol` fn2 and fn3). They are VERIFIED because the record is reproducible. VERIFIED does not mean the vulnerability is real.

## E8d: patch and re-assessment

The 5 true-positive reentrancy and arithmetic findings were patched with the pre-registered rules (checks-effects-interactions; `require` guard).

| Function | Class | Re-assessed class | Final state |
|---|---|---|---|
| etherstore.sol fn1 | reentrancy | 1 (p=0.99996) | PATCHED |
| buggy_19.sol (Re-entrancy) fn27 | reentrancy | 1 (p=0.99999) | PATCHED |
| buggy_19.sol (Re-entrancy) fn31 | reentrancy | 1 (p=0.983) | PATCHED |
| buggy_19.sol (Overflow) fn14 | arithmetic | 0 (p=0.998) | **CLOSED** |
| buggy_19.sol (Overflow) fn20 | arithmetic | 2 (p=0.555) | PATCHED |

- **Outcome: 1 of 5 closed.** All 5 re-assessments were reproduced by all 4 validators (19 `confirmClosure` transactions). The contract kept the 4 still-flagged findings in PATCHED, as required.
- **Interpretation:**
  - The model does not recognize the checks-effects-interactions reordering, even though the model input changes. It still flags all three reordered withdrawals with near-certainty.
  - This is a model limitation.
  - It also shows that submitting a patch cannot close a finding by itself.

## E8e: chain-only audit (auditor process without a key)

- **Baseline:** e1–e5 all passed.
  - e1 covered 61 events from registered senders: 15 UpdateCommitted, 5 GlobalPosted, 20 VerdictSubmitted, 7 FindingReported, 13 FindingStateChanged and 1 RolesSealed.
  - Reading the events took 1.0 s.
- **t1 (byte flipped in round-3 client_01 artifact):** flagged at round 3, `client_hash_mismatch:client_01`.
- **t2 (stage-5 checkpoint replaced by the seed-20261202 checkpoint):** flagged at e4, and e5 also failed.

## Transactions and cost

- E8a/c/d: 103 transactions, all with receipt status 1 (83 coordinator and confirmation transactions plus 20 verdicts).
- Effective gas price was 0 on every receipt.

Median gas and latency by transaction type:

| Transaction | Median gas | Median latency |
|---|---|---|
| submitUpdate | 85,893 | 1.53 s |
| submitGlobal | 395,924 | 1.87 s |
| submitVerdict | 160,711 (128,660–176,059) | 1.82 s |
| reportFinding | 193,089 | 1.76 s |
| confirmFinding | 55,019 | 1.83 s |
| patchFinding | 100,525 | 1.87 s |
| confirmClosure | 55,068 | 1.82 s |
| deploy | 2,542,096 | – |

## Scope limits

- Everything ran on one host.
- The client, aggregator and gateway keys are distinct accounts held in the coordinator process.
- Validators create their own keys inside separate processes.
- The artifact store is a shared filesystem.
- The test network has zero fees, and there were no concurrent submitters from other parties.
