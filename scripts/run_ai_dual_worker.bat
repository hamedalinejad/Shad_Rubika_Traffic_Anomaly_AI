@echo off
setlocal
set "PIP_NO_INDEX=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PROJECT_ROOT=%~dp0.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
pushd "%PROJECT_ROOT%" || exit /b 1
set "PY=%PROJECT_ROOT%\bin\python\python.exe"
echo Python: "%PY%"
"%PY%" run_ai_dual_worker.py --days 100 --interval 10
set "RC=%ERRORLEVEL%"
echo AI V4 worker stopped with code %RC%.
pause
popd
exit /b %RC%
:failed
echo ERROR: AI dependencies could not be installed.
pause
popd
exit /b 1
