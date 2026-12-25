@echo off
setlocal
set "PIP_NO_INDEX=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
cd /d "%~dp0.."
set "PY=python"
if exist "%~dp0..\bin\python\python.exe" set "PY=%~dp0..\bin\python\python.exe"
if exist "%~dp0..\bin\Python\python.exe" set "PY=%~dp0..\bin\Python\python.exe"
echo Read-only SQLite health check. Stop Collector, AI Worker and Dashboard first.
"%PY%" scripts\check_sqlite_health.py %*
echo.
pause
endlocal
