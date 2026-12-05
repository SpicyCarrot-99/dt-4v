@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ==================================================
echo   DT-4V: Dual-Track 4-Layer Android Vision Engine
echo ==================================================

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating Python virtual environment .venv...
    where uv >nul 2>nul
    if %errorlevel%==0 (
        uv venv .venv --python 3.10
    ) else (
        python -m venv .venv
    )
    if not exist ".venv\Scripts\python.exe" (
        echo [ERROR] Failed to create .venv. Ensure Python 3.10+ is installed.
        pause
        exit /b 1
    )
    echo [2/3] Installing dependencies from requirements.txt...
    where uv >nul 2>nul
    if %errorlevel%==0 (
        uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    ) else (
        .venv\Scripts\pip.exe install -r requirements.txt
    )
)

set PYTHON=".venv\Scripts\python.exe"
echo [3/3] Checking ADB / scrcpy / CUDA / VLM environment...
%PYTHON% -m src.cli probe

:MENU
echo.
echo Select an action:
echo   [1] Run Demo Settings Flow (Offline Mock)
echo   [2] Run Demo Settings Flow (Live Android Device)
echo   [3] Run Track A Real-time Pixel Loop (Offline Mock)
echo   [4] Run Dual-Track Auto Engine (Offline Mock)
echo   [5] Capture Live ROI Crop Tool (tools\crop_roi.py --live)
echo   [6] Run Latency Benchmark (bench\bench_latency.py)
echo   [7] Run Full Unit Tests (pytest tests/)
echo   [8] Re-probe ADB Devices & Environment
echo   [0] Exit
set /p CHOICE=Enter choice [0-8]: 

if "%CHOICE%"=="1" (
    %PYTHON% -m src.cli run-flow flows\demo_settings.yaml --mock
    goto MENU
)
if "%CHOICE%"=="2" (
    %PYTHON% -m src.cli run-flow flows\demo_settings.yaml
    goto MENU
)
if "%CHOICE%"=="3" (
    %PYTHON% -m src.cli track-a --mock --cycles 30
    goto MENU
)
if "%CHOICE%"=="4" (
    %PYTHON% -m src.cli auto --flow flows\demo_settings.yaml --mock
    goto MENU
)
if "%CHOICE%"=="5" (
    %PYTHON% tools\crop_roi.py --live --out roi_template.png
    goto MENU
)
if "%CHOICE%"=="6" (
    %PYTHON% bench\bench_latency.py
    goto MENU
)
if "%CHOICE%"=="7" (
    .venv\Scripts\pytest.exe tests\ -v
    goto MENU
)
if "%CHOICE%"=="8" (
    %PYTHON% -m src.cli probe
    goto MENU
)
if "%CHOICE%"=="0" exit /b 0
goto MENU
