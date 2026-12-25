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
"%PY%" -c "import sys,sysconfig,runpy,os;sys.path.insert(0,os.getcwd());sys.path.append(sysconfig.get_path('purelib'));runpy.run_module('ai_engine.dual_train',run_name='__main__')" --days 100
if errorlevel 1 goto :failed
pause
popd
exit /b 0
:failed
echo ERROR: AI training dependencies or training process failed.
pause
popd
exit /b 1
