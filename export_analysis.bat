@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "PY=python"
if exist "bin\python\python.exe" set "PY=bin\python\python.exe"

set "LOGDIR=data\ai_engine"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
set "BATLOG=%LOGDIR%\export_bat_last.txt"

echo === export_analysis.bat === > "%BATLOG%"
echo started=%DATE% %TIME%>> "%BATLOG%"
echo cwd=%CD%>> "%BATLOG%"
echo py=%PY%>> "%BATLOG%"
"%PY%" --version >> "%BATLOG%" 2>&1
echo args=%*>> "%BATLOG%"

"%PY%" export_analysis.py %*
set "RC=%ERRORLEVEL%"

echo exit_code=%RC%>> "%BATLOG%"
echo finished=%DATE% %TIME%>> "%BATLOG%"
echo.
echo BAT log: %CD%\%BATLOG%
echo exit_code=%RC%

if not "%RC%"=="0" (
  echo.
  echo WARNING: export finished with non-zero exit code %RC%
  echo   0 = ok, 2 = missing/empty diagnostics, 3 = partial, 1 = error
  echo See data\ai_engine\export_last_run.json and the BAT log above.
)

exit /b %RC%
