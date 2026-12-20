@echo off
setlocal
pushd "%~dp0" >nul 2>&1 || (
  echo [error] Cannot access script folder: %~dp0
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "tools\doctor.ps1" -AutoFix
set "EC=%ERRORLEVEL%"
pause
popd
exit /b %EC%
