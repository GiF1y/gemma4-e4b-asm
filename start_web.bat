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

if not exist "%MODEL%" (
  echo [error] Model not found: %MODEL%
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

set "GPU_ARGS=--device cpu"
if exist "%GPU_SRV%" (
  set "GPU_ARGS=--gpu-server "%GPU_SRV%" --gpu-server-dir "runtime\win-vulkan" --device auto"
  echo [info] GPU Vulkan runtime detected ^(auto-detect with CPU fallback^).
) else (
  echo [info] Starting in CPU mode.
)

echo [info] Starting Gemma 4 E4B Q4 hub on http://127.0.0.1:8080 ...
echo [info] Close this window or click "Stop server" in the browser to exit cleanly.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 40;$i++){try{Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8080/api/status' -TimeoutSec 1|Out-Null;Start-Process 'http://127.0.0.1:8080';break}catch{Start-Sleep -Milliseconds 300}}"

set "LITE_ARGS="
if exist "%MODEL_LITE%" set "LITE_ARGS=--model-lite "%MODEL_LITE%""

"%HUB%" --server "%CPU_SRV%" --server-dir "runtime\win" %GPU_ARGS% --model "%MODEL%" %LITE_ARGS% --mmproj "%MMPROJ%" --web "web\index.html" --port 8080
set "EC=%ERRORLEVEL%"
if not "%EC%"=="0" (
  echo [error] Hub exited with code %EC%. Check build\llama-server.log for details.
)
pause
popd
exit /b %EC%
