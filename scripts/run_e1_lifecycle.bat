@echo off
set PYTHON=C:\Users\engrs\anaconda3\envs\pure\python.exe
set PYTHONPATH=%~dp0..

echo === E1_lifecycle: mock lifecycle run ===
%PYTHON% -m src.fl_loop ^
    --config configs/config_gat.yaml ^
    --experiment-name E1_lifecycle

if errorlevel 1 (
    echo [ERROR] E1_lifecycle failed
    exit /b 1
)

echo.
echo === simulate_patch: patch all VERIFIED entries from rounds 1-7 ===
%PYTHON% scripts/simulate_patch.py E1_lifecycle

echo.
echo === Done ===
