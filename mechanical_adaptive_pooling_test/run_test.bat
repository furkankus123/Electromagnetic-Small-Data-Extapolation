@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "model_python=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%model_python%" set "model_python=%USERPROFILE%\AppData\Local\Programs\Python\Python312\python.exe"
if exist "%model_python%" (
    "%model_python%" -B test_model.py
) else (
    py -3.12 -B test_model.py
)
set "model_exit=%errorlevel%"
popd
if /i not "%~1"=="--quiet" pause
exit /b %model_exit%
