@echo off
set PYTHON=C:\Users\engrs\anaconda3\envs\pure\python.exe
set PYTHONPATH=%~dp0..

if "%PURECHAIN_PRIVATE_KEY%"=="" (
    echo [ERROR] Set PURECHAIN_PRIVATE_KEY before running this script.
    echo   Example: set PURECHAIN_PRIVATE_KEY=0xYOUR_KEY_HERE
    exit /b 1
)

echo === E1_purechain_lifecycle: deploy VulnLifecycle on PureChain ===
%PYTHON% scripts/deploy_lifecycle_purechain.py E1_lifecycle

if errorlevel 1 (
    echo [ERROR] deploy_lifecycle_purechain.py failed
    exit /b 1
)

echo.
echo === Done. Check outputs/E1_purechain_lifecycle/lifecycle_summary.json ===
