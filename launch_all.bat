@echo off
setlocal
cd /d "%~dp0"
set "PY=%~dp0bin\python\python.exe"
set "PIP_NO_INDEX=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
rem Bound native math pools inherited by the dashboard and AI workers.
if not defined OMP_NUM_THREADS set "OMP_NUM_THREADS=2"
if not defined MKL_NUM_THREADS set "MKL_NUM_THREADS=2"
if not defined OPENBLAS_NUM_THREADS set "OPENBLAS_NUM_THREADS=2"
if not defined SHADRUBIKA_AI_THREADS set "SHADRUBIKA_AI_THREADS=2"
if not exist "%PY%" (
 echo Missing bin\python\python.exe. Extract this update next to your existing bin folder.
 goto failed
)
echo TrafficWatch 1.4.1 - checking external Python and four models offline...
"%PY%" -u offline.py start
if errorlevel 1 goto failed
echo [1/4] Collector
start "Shad Rubika Collector V4" cmd.exe /d /k ""%~dp0scripts\run_collector_v4_loop.bat""
echo [2/4] Dashboard
start "Shad Rubika Dashboard" cmd.exe /d /k ""%~dp0run_dashboard.bat""
echo [3/4] LightGBM + CatBoost + River
start "Shad Rubika AI Worker" cmd.exe /d /k ""%~dp0scripts\run_ai_dual_worker.bat""
echo [4/4] Toto + Chronos
start "Toto + Chronos" cmd.exe /d /k ""%PY%" -u "%~dp0run_foundation.py""
exit /b 0
:failed
echo Startup stopped. Review the first error above. Existing data files are unchanged.
pause
exit /b 1
