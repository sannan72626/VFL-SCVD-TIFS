# E8 addendum: live end-to-end deployment on PureChain

**Status.** This addendum was written after E1–E7 were complete. It was fixed, and its
SHA-256 recorded in `PROTOCOL_E8.sha256`, before any E8 contract was deployed and before
any E8 transaction was sent. It does not change E1–E7. Any departure from it goes into
`DEVIATIONS.md` under D8.

**Motivation.**
- E7 published records from a single account to contracts without access control.
- Quorum was counted off-chain from a local mirror.
- Training used in-process validators and a mock ledger.
- E8 tests the intended design end to end on the live PureChain test network
  (chain ID 900520900520):
  - every role has its own registered account;
  - the quorum is computed by the contract;
  - a model is installed only after on-chain finalization;
  - validators are separate OS processes that read rounds from the chain and sign their
    own verdict transactions;
  - prediction findings can be published only for an on-chain-finalized model.

No file under `src/` is changed. New code lives in `scripts/iotj_live_*.py`, and the new
contract lives in `iotj_experiments/purechain/contracts/FLAuditRegistry.sol`.

## 1. Contract `FLAuditRegistry` (solc 0.8.20, optimizer 200, EVM berlin)

### Roles

The deploying **owner** account registers:
- 3 client accounts, each bound to a client id;
- 1 aggregator;
- 4 validators;
- 1 gateway;
- the quorum q = 3.

The owner then calls `seal()`, and no further role changes are possible. The owner has no
role in rounds or findings.

### Round rules

- **`submitUpdate(round, hash)`**
  - Callers: registered clients only.
  - One update per (round, client).
  - Allowed only before the round's candidate is posted.
  - Round r > 1 requires round r−1 to be finalized.
- **`submitGlobal(round, digest, metadataJson)`**
  - Caller: the aggregator only.
  - Once per round.
  - Requires updates from all registered clients.
- **`submitVerdict(round, verdict, recomputed, reported)`**
  - Callers: registered validators only.
  - Once per (round, validator).
  - `reported` must equal the posted digest.
  - An OK verdict must have `recomputed == posted`.
  - **Finalization:** when the number of OK verdicts reaches q, the round becomes
    FINALIZED, with accepted digest = posted digest.
  - **Rejection:** when the number of REJECT verdicts exceeds n − q, the round becomes
    REJECTED.
  - Verdicts arriving after the decision are recorded but do not change it.

### Findings

- **`reportFinding(sourceHash, functionKey, round, modelDigest, class, recordDigest, confidence)`**
  - Caller: the gateway only.
  - `modelDigest` must be the accepted digest of a FINALIZED `round`.
  - The id is keccak256(sourceHash, functionKey, round, modelDigest), the on-chain form of
    the paper's record identifier.
  - Write-once.
- **`confirmFinding(id, recordDigest)`**
  - Callers: validators, once each.
  - The digest must equal the reported one.
  - q confirmations move the finding from REPORTED to VERIFIED.
- **`patchFinding(id, patchedSourceHash, reassessDigest, reassessClass)`**
  - Caller: the gateway.
  - Allowed only from VERIFIED; moves the finding to PATCHED.
- **`confirmClosure(id, reassessDigest)`**
  - Callers: validators, once each.
  - The digest must match.
  - q confirmations close the finding (CLOSED) only if `reassessClass == 0`.

### Mined reverts

Every rule violation reverts. Probes in E8b are sent as mined transactions with a fixed gas
limit, so that a rejection appears on chain as a failed receipt (status 0).

## 2. Accounts and keys

- The owner key is read from `PURECHAIN_PRIVATE_KEY`. It is used only to deploy, register
  and seal, and is then dropped from the process environment. It is never printed, logged
  or written to disk.
- Each validator process generates its own secp256k1 account in memory and reveals only
  its address.
- The coordinator generates the client, aggregator and gateway accounts in memory.
  Clients and the aggregator are simulated in one process, so they are separate on-chain
  identities but not separate trust domains. This limitation is stated in the paper.
- No role key is written to disk.

## 3. E8a: live-ledger federated training

- **Configuration.** That of `iotj_seed20261201_fedavg` (frozen split, 3 clients, 5 rounds,
  2 threads), renamed `iotj_live_s20261201_fedavg` under `iotj_experiments/runs/live/`.
- **Execution.**
  - The unmodified `fl_loop.run` is used.
  - At runtime, the ledger object is replaced by the live adapter, and the validator
    objects by proxies to the four validator processes.
  - Each validator process reads the round's updates and candidate from the contract, not
    from a file. It replays the round with the unmodified `Validator` against the off-chain
    artifact store, then sends its own verdict transaction.
  - `finalize_round` reads the round status and accepted digest from the contract, and
    installation uses that digest.

**Primary checks**

| ID | Check |
|---|---|
| a1 | All 5 rounds are FINALIZED on chain and installed. |
| a2 | The 5 accepted digests equal those of the mock-ledger run `iotj_seed20261201_fedavg`. This is predicted, because the ledger does not enter the computation. A mismatch is reported, not hidden. |
| a3 | Reported but not tested: chain time per round, transactions per round, gas by type, and the chain share of round wall time. |

## 4. E8b: adversarial scenarios on the live chain

- Each scenario gets a fresh deployment and its own role accounts.
- Each uses round 1 of the recorded mock-ledger run `iotj_seed20261201_fedavg`: its
  artifact store is read-only, and a temporary copy is made where an artifact is tampered
  with.
- Validators query in a fixed order, v0 to v3.

| ID | Setup | Expected on-chain outcome |
|---|---|---|
| B1 | honest | FINALIZED |
| B2 | aggregator posts digest with last byte flipped | REJECTED |
| B3 | B2 + v0 always-OK | REJECTED |
| B4 | honest + v0 always-REJECT | FINALIZED |
| B5 | B2 + v0, v1, v2 colluding always-OK | FINALIZED with the tampered digest (the q limit) |
| B6 | one byte of client_01's round-1 artifact changed in the store copy; recorded digest posted | REJECTED |

**Probes** (in the B1 deployment unless noted; each one is expected to give a mined
status-0 receipt):

| ID | Probe |
|---|---|
| P1 | verdict from an unregistered account |
| P2 | second verdict from the same validator |
| P3 | second update from the same client and round |
| P4 | global posted by a client account |
| P5 | verdict whose `reported` differs from the posted digest (B2 deployment, before the verdicts) |
| P6 | role registration after seal |
| P7 | finding that cites a non-finalized digest (B2's rejected digest) |
| P8 | duplicate finding |
| P9 | update for round 2 when round 1 is not finalized (B2 deployment) |
| P10 | OK verdict whose `recomputed` differs from the posted digest (B2 deployment) |

**Outcome:** the number of scenarios and probes that match their expected outcome, out
of 16.

## 5. E8c: findings and quorum verification

- After E8a, the gateway runs bound inference with the installed stage-5 model on every
  function in the frozen test split (`data/splits/fgat_v3/test.json`).
- It reports one finding for each function predicted vulnerable.
- Each validator process independently:
  1. checks that the checkpoint's state digest equals the on-chain accepted digest;
  2. rebuilds the function's graph from source;
  3. recomputes the record with bound inference;
  4. confirms only if its digest matches.

**Checks**

| ID | Check |
|---|---|
| c1 | The number of distinct on-chain findings equals the number published (E7 lost 3 of 10 to key collisions). |
| c2 | The number of findings reaching VERIFIED, and any reproduction mismatch. |

## 6. E8d: patch and re-assessment

- **Scope.** Every VERIFIED finding that is a true positive of class reentrancy or
  arithmetic. Timestamp findings are excluded, because no semantics-preserving rule is
  fixed for them.
- **Patch rules**, written by hand in a copy of the source file under
  `iotj_experiments/e8/patches/`:
  - reentrancy: checks-effects-interactions, i.e. the state update is moved before the
    external call, with no other change;
  - arithmetic: an explicit `require` overflow or underflow guard immediately before the
    operation, with no other change.
- **Process.**
  1. The gateway re-assesses the patched function with the same model and calls
     `patchFinding`.
  2. Validators reproduce the re-assessment and confirm it.
  3. CLOSED is reached only if the model predicts class 0 for the patched function.
     Otherwise the finding stays PATCHED, and this is reported.
- **Meaning of CLOSED:** "the accepted model no longer flags the patched function". It is
  not proof of remediation.

## 7. E8e: chain-only audit

An auditor process without a key reads, from the E8a contract only:
- the roles;
- each round's updates, candidate, metadata, verdicts and senders;
- the findings.

Given the off-chain artifact store, it checks:

| ID | Check |
|---|---|
| e1 | Every record was sent by an account registered for that role. |
| e2 | Every FINALIZED round has ≥ q OK verdicts on its posted digest. |
| e3 | Replaying each round with the unmodified `Validator` reproduces the posted digest. |
| e4 | The stage-5 checkpoint's state digest equals the round-5 accepted digest. |
| e5 | Every finding cites a finalized digest, and its record is reproducible. |

**Tamper tests:**
- (t1) one byte changed in the round-3 client_01 artifact, in a copy of the store;
- (t2) the stage-5 checkpoint replaced by the mock run's seed-20261202 checkpoint.

The auditor must flag t1 at round 3 and t2 at check e4.

## 8. Reporting

All transaction hashes, blocks, gas and latencies are written to
`iotj_experiments/results/e8/`. Results are reported as observed, including failures.
