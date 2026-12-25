@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist "bin\python\python.exe" set "PY=%~dp0bin\python\python.exe"
"%PY%" offline.py prepare %*
if errorlevel 1 (
  echo FAILED. See the first error above.
  exit /b 1
)
exit /b 0
