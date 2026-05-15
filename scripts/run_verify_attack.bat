@echo off
REM Honest clients but a dishonest aggregator that posts a corrupted global hash.
REM The validator committee should detect every round's mismatch and reject.
cd /d "%~dp0\.."
python -m src.fl_loop ^
  --config configs/config.yaml ^
  --experiment-name dishonest_aggregator ^
  --split iid ^
  --dp-enabled false ^
  --client-attack-enabled false ^
  --aggregator-dishonest true
