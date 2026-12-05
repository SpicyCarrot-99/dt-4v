#!/usr/bin/env sh
# DT-4V Android (DSH proot Ubuntu / Termux) Shizuku setup & verification script
set -eu

echo "=== DT-4V On-Device Shizuku Setup Check ==="
if [ ! -e /system/bin/app_process ]; then
  echo "[WARN] /system/bin/app_process is not accessible (DSH proot Ubuntu)."
  echo "       Shizuku rish cannot run inside proot; use: bash scripts/setup_android_dsh.sh (Wireless Debugging loopback ADB)."
  exit 1
fi
if command -v apt-get >/dev/null 2>&1; then
  echo "[ENV] Detected Debian/Ubuntu (proot) environment."
elif command -v pkg >/dev/null 2>&1; then
  echo "[ENV] Detected Termux environment."
fi

RISH_BIN="${DT4V_RISH_BIN:-$(command -v rish || true)}"
if [ -z "$RISH_BIN" ] && [ -f "$HOME/.dsh/bin/rish" ]; then
  RISH_BIN="$HOME/.dsh/bin/rish"
fi

if [ -z "$RISH_BIN" ]; then
  echo "[MISSING] rish not found."
  echo "  1. Open Shizuku App -> Use in terminal apps -> Export files."
  echo "  2. Copy rish and rish_shizuku.dex into ~/.dsh/bin/ (or \$PREFIX/bin/) and chmod +x rish."
  exit 1
fi
echo "[OK] rish: $RISH_BIN"

if ! "$RISH_BIN" -c "id" | grep -qE "uid=(2000|0)"; then
  echo "[ERROR] rish -c id failed. Ensure Shizuku service is running and authorized."
  exit 1
fi
echo "[OK] Shizuku shell authorized: $("$RISH_BIN" -c "id")"

if [ ! -f "${DT4V_SCRCPY_SERVER:-./scrcpy-server}" ]; then
  echo "[WARN] scrcpy-server not found in current dir or DT4V_SCRCPY_SERVER."
  echo "       Copy scrcpy-server from scrcpy release and export DT4V_SCRCPY_SERVER=/path/to/scrcpy-server"
else
  echo "[OK] scrcpy-server found."
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[WARN] ffmpeg not found. Install ffmpeg (apt install -y ffmpeg) for H.264 decoding."
else
  echo "[OK] ffmpeg: $(command -v ffmpeg)"
fi

echo "=== Setup check passed. Run: python3 -m src.cli probe ==="
