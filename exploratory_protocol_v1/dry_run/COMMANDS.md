# exploratory_protocol_v1 — exact commands run in the preparation session

Working directory: repository root (/home/sannan/VFL-SCVD-TIFS). `S` is the session scratchpad
(/tmp/claude-1000/-home-sannan-VFL-SCVD-TIFS/572630d9-2263-4953-911e-3e7288fc28ae/scratchpad);
`$S/ts_overlay` supplies the typing shim used by every earlier session.

    PY='CUDA_VISIBLE_DEVICES="" PYTHONPATH=$S/ts_overlay:. env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B -W ignore'

1. Allocation (manifest only):        $PY scripts/explv1_build_allocation.py
2. Configurations:                    $PY scripts/explv1_write_configs.py
3. Data-construction dry run:         $PY scripts/explv1_dry_run.py $S/explv1_dry_scratch
   exit 0, 24 s wall clock on CPU; stdout in dry_run/stdout.txt;
   results.json sha256 4970263b4157a84b9219d4dde3f373393387603322f41a1f28b35c08e216edb1
4. Focused tests:                     $PY -m pytest -q -p no:cacheprovider --basetemp=<fresh> tests/test_full_training_allocation.py
   -> 34 passed
5. Bounded regression (closure set):  $PY -m pytest -q -p no:cacheprovider --basetemp=<fresh> tests/test_v3_guard_repair.py \
       tests/test_model_binding.py tests/test_modes.py tests/test_hashing.py tests/test_gat_model_v3.py tests/test_lifecycle.py \
       tests/test_validator_weights.py tests/test_secagg.py tests/test_validator.py tests/test_aggregator.py tests/test_duplicates.py \
       <the 12 fixture-free tests/test_v3_federated.py node IDs listed in V3_REPAIR_CLOSURE.md §3>
   -> 235 passed (same count as the closure run)
6. Compatibility entry points:        $PY -m pytest -q -p no:cacheprovider --basetemp=<fresh> compat_v3guard/test_compat_v3guard.py
   -> 16 passed

The side files written by the constructors in step 3 (empty artifact directories and one mock-chain ledger file per condition)
went to $S/explv1_dry_scratch, outside the repository. No run directory was created under
exploratory_protocol_v1/runs.
