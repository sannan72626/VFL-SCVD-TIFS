@echo off
REM Run all four headline experiments back-to-back.
cd /d "%~dp0\.."

call scripts\run_baseline.bat
if errorlevel 1 goto :error

call scripts\run_dp.bat
if errorlevel 1 goto :error

call scripts\run_verify_attack.bat
if errorlevel 1 goto :error

REM Non-IID variant of the baseline.
python -m src.fl_loop ^
  --config configs/config.yaml ^
  --experiment-name baseline_non_iid ^
  --split non_iid ^
  --dp-enabled false ^
  --client-attack-enabled false ^
  --aggregator-dishonest false
if errorlevel 1 goto :error

echo.
echo All experiments complete. See outputs\^<experiment^>\results\final_metrics.json.
goto :eof

:error
echo An experiment failed. Check the output above.
exit /b 1
