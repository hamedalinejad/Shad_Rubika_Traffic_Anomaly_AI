@echo off
setlocal
set "PIP_NO_INDEX=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
cd /d "%~dp0"
set "PY=%~dp0bin\python\python.exe"
if "%DASHBOARD_HOST%"=="" set "DASHBOARD_HOST=127.0.0.1"
if "%DASHBOARD_PORT%"=="" set "DASHBOARD_PORT=8765"
echo Starting dashboard with %PY%
echo Host=%DASHBOARD_HOST%  Port=%DASHBOARD_PORT%
if "%DASHBOARD_HOST%"=="127.0.0.1" echo Local-only binding. Use 0.0.0.0 only with API token and HTTPS origin.
if not exist "%~dp0web-dashboard\dist\index.html" (
  echo ERROR: Built dashboard missing: web-dashboard\dist\index.html
  echo Build the frontend on a development machine, then deploy web-dashboard\dist to this server.
  echo Node.js and npm are not required to RUN the dashboard.
  goto :dependency_failed
)
"%PY%" "%~dp0run_dashboard.py" --host %DASHBOARD_HOST% --port %DASHBOARD_PORT%
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" echo ERROR: Dashboard exited with code %RC%.
echo Dashboard process ended. This window will stay open so the exit reason remains visible.
pause
exit /b %RC%
:dependency_failed
echo ERROR: Dashboard runtime prerequisites or prebuilt frontend are missing. No server was started.
pause
exit /b 1
