@echo off
setlocal
cd /d "%~dp0web-dashboard"
call npm ci
if errorlevel 1 exit /b 1
call npm run build
if errorlevel 1 exit /b 1
cd /d "%~dp0"
call prepare_online.bat
exit /b %errorlevel%
