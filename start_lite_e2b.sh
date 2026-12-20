#!/usr/bin/env sh
cd "$(dirname "$0")" || exit 1

MODEL="models/google_gemma-4-E4B-it-Q4_0.gguf"
MODEL_LITE="models/google_gemma-4-E2B-it-Q4_0.gguf"
MMPROJ="models/mmproj-google_gemma-4-E4B-it-f16.gguf"
CPU_SRV="$(find runtime/linux -maxdepth 2 -type f -name llama-server 2>/dev/null | head -n 1)"
GPU_SRV="$(find runtime/linux-vulkan -maxdepth 2 -type f -name llama-server 2>/dev/null | head -n 1)"

if [ ! -f "$MODEL_LITE" ]; then
  echo "[error] Lite model not found: $MODEL_LITE"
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

NCPUS="$(nproc 2>/dev/null || echo 2)"
THREADS=$((NCPUS / 2))
[ "$THREADS" -lt 1 ] && THREADS=1
[ "$THREADS" -gt 12 ] && THREADS=12

echo "[info] LITE MODE: Gemma 4 E2B Q4_0 (CPU, ctx=2048, threads=$THREADS)..."
if command -v xdg-open >/dev/null 2>&1; then
  (sleep 2 && xdg-open "http://127.0.0.1:8080" >/dev/null 2>&1) &
fi

if [ -x "./build/gemma4-hub" ]; then
  CPU_DIR="$(dirname "$CPU_SRV")"
  if [ -n "$GPU_SRV" ] && [ -f "$GPU_SRV" ]; then
    GPU_DIR="$(dirname "$GPU_SRV")"
    exec ./build/gemma4-hub --server "$CPU_SRV" --server-dir "$CPU_DIR" --gpu-server "$GPU_SRV" --gpu-server-dir "$GPU_DIR" --device cpu --ctx 2048 --model "$MODEL" --model-lite "$MODEL_LITE" --model-variant e2b --mmproj "$MMPROJ" --web "web/index.html" --port 8080
  else
    exec ./build/gemma4-hub --server "$CPU_SRV" --server-dir "$CPU_DIR" --device cpu --ctx 2048 --model "$MODEL" --model-lite "$MODEL_LITE" --model-variant e2b --mmproj "$MMPROJ" --web "web/index.html" --port 8080
  fi
else
  exec "$CPU_SRV" -m "$MODEL_LITE" --host 127.0.0.1 --port 8080 -c 2048 -t "$THREADS"
fi
