@echo off
REM D3 re-run after Krum accumulation order fix.
set PYTHON=C:\Users\engrs\anaconda3\envs\pure\python.exe
cd /d "%~dp0\.."

echo.
echo ============================================================
echo  D3 (rerun): Krum + sign_flip + 20%% malicious
echo ============================================================
%PYTHON% -m src.fl_loop ^
  --config configs/config_gat.yaml ^
  --experiment-name trust_D3 ^
  --aggregation-rule krum ^
  --client-attack-enabled true ^
  --attack-type sign_flip ^
  --malicious-ratio 0.2
if errorlevel 1 (
  echo D3 rerun failed.
  exit /b 1
)
echo.
echo D3 rerun complete. Run: %PYTHON% scripts/compare_trust.py
