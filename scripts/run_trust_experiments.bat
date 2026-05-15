@echo off
REM Phase 3: Trust-Aware Aggregation experiments D1-D5
REM Uses config_gat.yaml (GAT model, mock backend, 15 rounds, 5 clients)
set PYTHON=C:\Users\engrs\anaconda3\envs\pure\python.exe
cd /d "%~dp0\.."

echo.
echo ============================================================
echo  D1: FedAvg + sign_flip + 20%% malicious
echo ============================================================
%PYTHON% -m src.fl_loop ^
  --config configs/config_gat.yaml ^
  --experiment-name trust_D1 ^
  --aggregation-rule fedavg ^
  --client-attack-enabled true ^
  --attack-type sign_flip ^
  --malicious-ratio 0.2
if errorlevel 1 goto :error

echo.
echo ============================================================
echo  D2: FLTrust + sign_flip + 20%% malicious
echo ============================================================
%PYTHON% -m src.fl_loop ^
  --config configs/config_gat.yaml ^
  --experiment-name trust_D2 ^
  --aggregation-rule fltrust ^
  --client-attack-enabled true ^
  --attack-type sign_flip ^
  --malicious-ratio 0.2
if errorlevel 1 goto :error

echo.
echo ============================================================
echo  D3: Krum + sign_flip + 20%% malicious
echo ============================================================
%PYTHON% -m src.fl_loop ^
  --config configs/config_gat.yaml ^
  --experiment-name trust_D3 ^
  --aggregation-rule krum ^
  --client-attack-enabled true ^
  --attack-type sign_flip ^
  --malicious-ratio 0.2
if errorlevel 1 goto :error

echo.
echo ============================================================
echo  D4: FLTrust + sign_flip + 30%% malicious
echo ============================================================
%PYTHON% -m src.fl_loop ^
  --config configs/config_gat.yaml ^
  --experiment-name trust_D4 ^
  --aggregation-rule fltrust ^
  --client-attack-enabled true ^
  --attack-type sign_flip ^
  --malicious-ratio 0.3
if errorlevel 1 goto :error

echo.
echo ============================================================
echo  D5: FLTrust + backdoor + 20%% malicious
echo ============================================================
%PYTHON% -m src.fl_loop ^
  --config configs/config_gat.yaml ^
  --experiment-name trust_D5 ^
  --aggregation-rule fltrust ^
  --client-attack-enabled true ^
  --attack-type backdoor ^
  --malicious-ratio 0.2
if errorlevel 1 goto :error

echo.
echo All D1-D5 experiments complete.
echo Run: %PYTHON% scripts/compare_trust.py
goto :eof

:error
echo Experiment failed. Check output above.
exit /b 1
