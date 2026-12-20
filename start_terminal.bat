@echo off
setlocal
pushd "%~dp0" >nul 2>&1 || (
  echo [error] Cannot access script folder: %~dp0
  pause
  exit /b 1
)

set "MODEL=models\google_gemma-4-E4B-it-Q4_0.gguf"
set "CLI=runtime\win\llama-cli.exe"

if not exist "%MODEL%" (
  echo [error] Model not found: %MODEL%
  pause
  popd
  exit /b 1
)
if not exist "%CLI%" (
  echo [error] Runtime not found: %CLI%
  pause
  popd
  exit /b 1
)

"%CLI%" -m "%MODEL%" -c 4096
set "EC=%ERRORLEVEL%"
pause
popd
exit /b %EC%
