@echo off
setlocal EnableExtensions
set "PIP_NO_INDEX=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PROJECT_ROOT=%~dp0.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
pushd "%PROJECT_ROOT%" || exit /b 1

set "PY=%PROJECT_ROOT%\bin\python\python.exe"
set "LOGDIR=%PROJECT_ROOT%\data\ai_engine\launcher_logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
set "LOG=%LOGDIR%\ai_training_launcher.log"
echo.>>"%LOG%"
echo ===== AI training launch %DATE% %TIME% =====>>"%LOG%"
echo project_root=%PROJECT_ROOT%>>"%LOG%"
echo python=%PY%>>"%LOG%"

if not exist "%PY%" (
  echo ERROR: Portable Python is missing: "%PY%"
  echo ERROR: Portable Python is missing: "%PY%">>"%LOG%"
  set "RC=2"
  goto :finished
)
if not exist "%PROJECT_ROOT%\run_ai_dual_train.py" (
  echo ERROR: Portable training entry point is missing: run_ai_dual_train.py
  echo ERROR: Portable training entry point is missing: run_ai_dual_train.py>>"%LOG%"
  set "RC=2"
  goto :finished
)
if not exist "%PROJECT_ROOT%\ai_engine\dual_train.py" (
  echo ERROR: Training module is missing: ai_engine\dual_train.py
  echo ERROR: Training module is missing: ai_engine\dual_train.py>>"%LOG%"
  set "RC=2"
  goto :finished
)
if not exist "%PROJECT_ROOT%\collector_v4\registry.json" (
  echo ERROR: Collector registry is missing: collector_v4\registry.json
  echo ERROR: Collector registry is missing: collector_v4\registry.json>>"%LOG%"
  set "RC=2"
  goto :finished
)
if not exist "%PROJECT_ROOT%\config\graph_configs.json" (
  echo ERROR: AI graph configuration is missing: config\graph_configs.json
  echo ERROR: AI graph configuration is missing: config\graph_configs.json>>"%LOG%"
  set "RC=2"
  goto :finished
)
where powershell.exe >nul 2>&1
if errorlevel 1 (
  echo ERROR: PowerShell is required for live console and persistent transcript logging.
  echo ERROR: PowerShell is required for transcript logging.>>"%LOG%"
  set "RC=2"
  goto :finished
)

echo Python: "%PY%"
echo Persistent log: "%LOG%"
echo Starting LightGBM + CatBoost training (100 days)...
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "try { Start-Transcript -Path '%LOG%' -Append -Force -ErrorAction Stop | Out-Null; & '%PY%' -u 'run_ai_dual_train.py' --days 100; $rc = $LASTEXITCODE; if ($null -eq $rc) { $rc = 1 } } catch { Write-Error $_; $rc = 1 } finally { Stop-Transcript -ErrorAction SilentlyContinue | Out-Null }; exit $rc"
set "RC=%ERRORLEVEL%"

:finished
echo training_exit_code=%RC%>>"%LOG%"
echo finished=%DATE% %TIME%>>"%LOG%"
if not "%RC%"=="0" (
  echo ERROR: AI training failed or did not start. Exit code: %RC%
  echo See: "%LOG%"
) else (
  echo AI training completed with exit code 0.
)
echo.
echo Log: "%LOG%"
pause
popd
exit /b %RC%
