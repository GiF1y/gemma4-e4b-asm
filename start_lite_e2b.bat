@echo off
setlocal
pushd "%~dp0" >nul 2>&1 || (
  echo [error] Cannot access script folder: %~dp0
  pause
  exit /b 1
)

set "MODEL=models\google_gemma-4-E4B-it-Q4_0.gguf"
set "MODEL_LITE=models\google_gemma-4-E2B-it-Q4_0.gguf"
set "MMPROJ=models\mmproj-google_gemma-4-E4B-it-f16.gguf"
set "CPU_SRV=runtime\win\llama-server.exe"
set "GPU_SRV=runtime\win-vulkan\llama-server.exe"
set "HUB=build\gemma4-hub.exe"

if not exist "%MODEL_LITE%" (
  echo [error] Lite model not found: %MODEL_LITE%
  pause
  popd
  exit /b 1
)
if not exist "%CPU_SRV%" (
  echo [error] CPU runtime not found: %CPU_SRV%
  pause
  popd
  exit /b 1
)
if not exist "%HUB%" (
  echo [error] Hub binary not found: %HUB%
  pause
  popd
  exit /b 1
)

set "GPU_ARGS="
if exist "%GPU_SRV%" (
  set "GPU_ARGS=--gpu-server "%GPU_SRV%" --gpu-server-dir "runtime\win-vulkan""
)

echo [info] LITE MODE: Gemma 4 E2B Q4_0 ^(starts on CPU, ctx=2048, GPU toggle available if Vulkan present^) starting on http://127.0.0.1:8080 ...
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 40;$i++){try{Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8080/api/status' -TimeoutSec 1|Out-Null;Start-Process 'http://127.0.0.1:8080';break}catch{Start-Sleep -Milliseconds 300}}"

"%HUB%" --server "%CPU_SRV%" --server-dir "runtime\win" %GPU_ARGS% --device cpu --ctx 2048 --model "%MODEL%" --model-lite "%MODEL_LITE%" --model-variant e2b --mmproj "%MMPROJ%" --web "web\index.html" --port 8080
set "EC=%ERRORLEVEL%"
if not "%EC%"=="0" (
  echo [error] Hub exited with code %EC%. Check build\llama-server.log for details.
)
pause
popd
exit /b %EC%
