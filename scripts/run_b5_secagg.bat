@echo off
REM Phase 4 Step 4.3: SecAgg experiment B5
set PYTHON=C:\Users\engrs\anaconda3\envs\pure\python.exe
cd /d "%~dp0\.."

echo.
echo ============================================================
echo  B5: GAT + SecAgg enabled
echo ============================================================
%PYTHON% -m src.fl_loop ^
  --config configs/config_gat.yaml ^
  --experiment-name B5_gat_secagg ^
  --secagg-enabled true ^
  --dp-enabled false
if errorlevel 1 (
  echo B5 failed.
  exit /b 1
)
echo.
echo B5 complete.
