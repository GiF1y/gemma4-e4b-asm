#!/usr/bin/env sh
cd "$(dirname "$0")" || exit 1

echo "============================================================"
echo " Gemma 4 Portable — Auto-Doctor & Self-Repair (Linux)"
echo "============================================================"
FIXED=0
ISSUES=0

# 1. Stop stuck processes
if command -v pkill >/dev/null 2>&1; then
  if pgrep -x gemma4-hub >/dev/null 2>&1 || pgrep -x llama-server >/dev/null 2>&1; then
    pkill -TERM -x gemma4-hub 2>/dev/null || true
    pkill -TERM -x llama-server 2>/dev/null || true
    sleep 1
    echo "[FIXED] Stopped stuck gemma4-hub / llama-server processes."
    FIXED=$((FIXED + 1))
  else
    echo "[OK] No orphaned processes."
  fi
fi

# 2. Ensure executable bits on Linux scripts & binaries (best effort on exFAT)
for f in start_web.sh start_cpu_safe.sh start_lite_e2b.sh start_terminal.sh repair.sh build/gemma4-hub; do
  [ -f "$f" ] && chmod +x "$f" 2>/dev/null || true
done
find runtime/linux runtime/linux-vulkan -maxdepth 2 -type f -name 'llama-*' -exec chmod +x {} \; 2>/dev/null || true
echo "[OK] Updated executable permissions (where supported by filesystem)."

# 3. Replace any accidental symlinks in runtime/linux* with real copies (exFAT safe)
if command -v find >/dev/null 2>&1; then
  for sym in $(find runtime/linux runtime/linux-vulkan -type l 2>/dev/null); do
    target="$(readlink -f "$sym" 2>/dev/null || true)"
    if [ -n "$target" ] && [ -f "$target" ]; then
      rm -f "$sym" && cp "$target" "$sym" && echo "[FIXED] Replaced symlink with copy: $sym" && FIXED=$((FIXED + 1))
    fi
  done
fi

# 4. Check GGUF model files
for m in models/google_gemma-4-E4B-it-Q4_0.gguf models/google_gemma-4-E2B-it-Q4_0.gguf models/mmproj-google_gemma-4-E4B-it-f16.gguf; do
  if [ -f "$m" ]; then
    echo "[OK] Found $m"
  else
    echo "[WARN] Missing $m"
  fi
done

# 5. Trim oversized log (> 5 MB)
if [ -f "build/llama-server.log" ]; then
  SZ="$(wc -c < "build/llama-server.log" 2>/dev/null || echo 0)"
  if [ "$SZ" -gt 5242880 ]; then
    tail -n 200 "build/llama-server.log" > "build/llama-server.log.tmp" && mv "build/llama-server.log.tmp" "build/llama-server.log"
    echo "[FIXED] Trimmed build/llama-server.log"
    FIXED=$((FIXED + 1))
  fi
fi

# 6. Rebuild Linux gemma4-hub if missing and gcc available
if [ ! -x "build/gemma4-hub" ] && command -v gcc >/dev/null 2>&1 && [ -f "src/gemma4_hub.c" ]; then
  mkdir -p build
  if gcc -O2 -Wall -Wextra src/gemma4_hub.c -o build/gemma4-hub -lpthread; then
    echo "[FIXED] Built build/gemma4-hub for Linux."
    FIXED=$((FIXED + 1))
  else
    echo "[FAIL] Failed to build build/gemma4-hub."
    ISSUES=$((ISSUES + 1))
  fi
fi

# 7. Recommend launcher by RAM
MEM_KB="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
if [ "$MEM_KB" -gt 0 ]; then
  MEM_GB=$((MEM_KB / 1024 / 1024))
  echo "[PC] Total RAM: ~${MEM_GB} GB"
  if [ "$MEM_GB" -lt 7 ]; then
    echo "[TIP] Use ./start_lite_e2b.sh"
  elif [ "$MEM_GB" -lt 11 ]; then
    echo "[TIP] Use ./start_lite_e2b.sh or ./start_cpu_safe.sh"
  else
    echo "[TIP] Use ./start_web.sh"
  fi
fi

echo "Summary: Fixed=$FIXED, Remaining Issues=$ISSUES"
exit "$ISSUES"
