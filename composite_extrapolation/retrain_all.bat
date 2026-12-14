@echo off
rem Double-click: retrains EVERY model from scratch on the current composite_dataset_extended.csv
rem (about 17-18 hours on the GPU), then writes all reports. Use it after the data changed, e.g.
rem corrected measurements or new samples. Earlier results are kept. Asks before starting.
rem Interrupted (PC restart)? Double-click again: it continues from the last 30-min checkpoint.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title Composite extrapolation study - retrain all models

set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PY%" (
    for /f "delims=" %%i in ('py -3.12 -c "import sys; print(sys.executable)" 2^>nul') do set "PY=%%i"
)
if not exist "%PY%" (
    echo Python 3.12 was not found. Install it, or edit the PY line in this file.
    pause
    exit /b 1
)

"%PY%" pipeline.py retrain
echo.
pause
