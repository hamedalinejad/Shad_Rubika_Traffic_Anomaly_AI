@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist "bin\python\python.exe" set "PY=bin\python\python.exe"
"%PY%" export_analysis.py %*
exit /b %errorlevel%
