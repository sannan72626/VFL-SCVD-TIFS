@echo off
REM Baseline FedAvg, IID split, no DP, no attack.
cd /d "%~dp0\.."
python -m src.fl_loop ^
  --config configs/config.yaml ^
  --experiment-name baseline ^
  --split iid ^
  --dp-enabled false ^
  --client-attack-enabled false ^
  --aggregator-dishonest false
