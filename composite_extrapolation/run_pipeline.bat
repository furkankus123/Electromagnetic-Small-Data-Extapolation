@echo off
rem Double-click: starts (or resumes) every model of the extrapolation study by itself and shows
rem the progress. Closing this window does NOT stop the run. Optional: run_pipeline.bat status /
rem compare / predict / stop.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title Composite extrapolation study

set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PY%" (
    for /f "delims=" %%i in ('py -3.12 -c "import sys; print(sys.executable)" 2^>nul') do set "PY=%%i"
)
if not exist "%PY%" (
    echo Python 3.12 was not found. Install it, or edit the PY line in this file.
    pause
    exit /b 1
)

"%PY%" pipeline.py %*
echo.
pause
