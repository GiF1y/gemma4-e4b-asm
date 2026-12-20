#!/usr/bin/env sh
cd "$(dirname "$0")" || exit 1

MODEL="models/google_gemma-4-E4B-it-Q4_0.gguf"
CLI="$(find runtime/linux -maxdepth 2 -type f -name llama-cli 2>/dev/null | head -n 1)"

if [ ! -f "$MODEL" ] || [ -z "$CLI" ] || [ ! -f "$CLI" ]; then
  echo "[error] Missing model or Linux llama-cli binary."
  exit 1
fi

chmod +x "$CLI" 2>/dev/null || true

NCPUS="$(nproc 2>/dev/null || echo 2)"
THREADS=$((NCPUS / 2))
[ "$THREADS" -lt 1 ] && THREADS=1
[ "$THREADS" -gt 12 ] && THREADS=12

MEM_KB="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
CTX=4096
if [ "$MEM_KB" -gt 0 ] && [ "$MEM_KB" -le 9216000 ]; then
  CTX=2048
fi

exec "$CLI" -m "$MODEL" -c "$CTX" -t "$THREADS"
