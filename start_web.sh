#!/usr/bin/env sh
cd "$(dirname "$0")" || exit 1

MODEL="models/google_gemma-4-E4B-it-Q4_0.gguf"
MODEL_LITE="models/google_gemma-4-E2B-it-Q4_0.gguf"
MMPROJ="models/mmproj-google_gemma-4-E4B-it-f16.gguf"
CPU_SRV="$(find runtime/linux -maxdepth 2 -type f -name llama-server 2>/dev/null | head -n 1)"
GPU_SRV="$(find runtime/linux-vulkan -maxdepth 2 -type f -name llama-server 2>/dev/null | head -n 1)"

if [ ! -f "$MODEL" ]; then
  echo "[error] Model not found: $MODEL"
  exit 1
fi
if [ -z "$CPU_SRV" ] || [ ! -f "$CPU_SRV" ]; then
  echo "[error] Linux CPU llama-server binary not found under runtime/linux/"
  exit 1
fi

chmod +x "$CPU_SRV" 2>/dev/null || true
if [ -n "$GPU_SRV" ] && [ -f "$GPU_SRV" ]; then
  chmod +x "$GPU_SRV" 2>/dev/null || true
fi
chmod +x "./build/gemma4-hub" 2>/dev/null || true

# Auto-detect safe thread count & context size for direct llama-server fallback.
NCPUS="$(nproc 2>/dev/null || echo 2)"
THREADS=$((NCPUS / 2))
[ "$THREADS" -lt 1 ] && THREADS=1
[ "$THREADS" -gt 12 ] && THREADS=12

MEM_KB="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
CTX=4096
if [ "$MEM_KB" -gt 0 ] && [ "$MEM_KB" -le 9216000 ]; then
  CTX=2048
fi

open_browser_when_ready() {
  if ! command -v xdg-open >/dev/null 2>&1; then
    return
  fi
  i=0
  while [ "$i" -lt 120 ]; do
    if command -v curl >/dev/null 2>&1; then
      if curl -sf -m 1 http://127.0.0.1:8080/api/status >/dev/null 2>&1 || curl -sf -m 1 http://127.0.0.1:8080/health >/dev/null 2>&1; then
        xdg-open "http://127.0.0.1:8080" >/dev/null 2>&1
        return
      fi
    elif command -v wget >/dev/null 2>&1; then
      if wget -q -T 1 -O /dev/null http://127.0.0.1:8080/api/status 2>/dev/null || wget -q -T 1 -O /dev/null http://127.0.0.1:8080/health 2>/dev/null; then
        xdg-open "http://127.0.0.1:8080" >/dev/null 2>&1
        return
      fi
    else
      sleep 3
      xdg-open "http://127.0.0.1:8080" >/dev/null 2>&1
      return
    fi
    i=$((i + 1))
    sleep 1
  done
}

open_browser_when_ready &

LITE_ARGS=""
[ -f "$MODEL_LITE" ] && LITE_ARGS="--model-lite $MODEL_LITE"

if [ -x "./build/gemma4-hub" ]; then
  CPU_DIR="$(dirname "$CPU_SRV")"
  if [ -n "$GPU_SRV" ] && [ -f "$GPU_SRV" ]; then
    GPU_DIR="$(dirname "$GPU_SRV")"
    echo "[info] Launching Gemma 4 Hub (GPU Vulkan auto-detect with CPU fallback)..."
    exec ./build/gemma4-hub --server "$CPU_SRV" --server-dir "$CPU_DIR" --gpu-server "$GPU_SRV" --gpu-server-dir "$GPU_DIR" --device auto --model "$MODEL" $LITE_ARGS --mmproj "$MMPROJ" --web "web/index.html" --port 8080
  else
    echo "[info] Launching Gemma 4 Hub (CPU mode)..."
    exec ./build/gemma4-hub --server "$CPU_SRV" --server-dir "$CPU_DIR" --device cpu --model "$MODEL" $LITE_ARGS --mmproj "$MMPROJ" --web "web/index.html" --port 8080
  fi
else
  echo "[info] build/gemma4-hub not found; launching llama-server directly (CPU, ctx=$CTX, threads=$THREADS)..."
  exec "$CPU_SRV" -m "$MODEL" --host 127.0.0.1 --port 8080 -c "$CTX" -t "$THREADS"
fi
