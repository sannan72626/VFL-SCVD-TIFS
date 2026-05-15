@echo off
REM FedAvg with differential privacy enabled at every client.
cd /d "%~dp0\.."
python -m src.fl_loop ^
  --config configs/config.yaml ^
  --experiment-name dp_fedavg ^
  --split iid ^
  --dp-enabled true ^
  --client-attack-enabled false ^
  --aggregator-dishonest false
