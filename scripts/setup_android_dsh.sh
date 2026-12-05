#!/usr/bin/env bash
# DT-4V Android (DSH proot Ubuntu / Termux) one-shot bootstrap script
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

echo "=== DT-4V Android Bootstrap ==="

# 1. Install system tools (Termux pkg first, then Debian/Ubuntu apt-get)
if [ -n "${TERMUX_VERSION:-}" ] || command -v pkg >/dev/null 2>&1; then
  echo "[ENV] Detected Termux environment."
  pkg update -y || true
  pkg install -y android-tools ffmpeg curl ca-certificates
elif command -v apt-get >/dev/null 2>&1; then
  echo "[ENV] Detected Debian/Ubuntu environment."
  SUDO=""
  if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  fi
  $SUDO apt-get update
  $SUDO apt-get install -y --no-install-recommends adb ffmpeg curl ca-certificates
else
  echo "[WARN] Neither pkg nor apt-get found; please install adb, ffmpeg, and curl manually."
fi

# 2. Check whether adb supports Wireless Debugging pairing (adb >= 30)
if command -v adb >/dev/null 2>&1; then
  if ! adb --help 2>&1 | grep -q 'pair'; then
    echo "[WARN] Installed adb ($(adb version | head -n 1)) does not support 'adb pair'."
    echo "       Upgrade to Ubuntu 24.04 (adb>=30), or run 'adb tcpip 5555' once via PC/Shizuku then 'adb connect 127.0.0.1:5555'."
  fi
fi

# 3. Resolve Python interpreter (.venv preferred)
if [ -x "$REPO_DIR/.venv/bin/python" ]; then
  PY_BIN="$REPO_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY_BIN="$(command -v python3)"
else
  echo "[ERROR] python3 not found."
  exit 1
fi
echo "[OK] Python: $PY_BIN"

# 4. Download scrcpy-server if missing (or --force)
FORCE_DL=0
if [ "${1:-}" = "--force" ]; then
  FORCE_DL=1
fi

SCRCPY_URL="${DT4V_SCRCPY_SERVER_URL:-https://github.com/Genymobile/scrcpy/releases/download/v5.0.1/scrcpy-server-v5.0.1}"
if [ ! -f "$REPO_DIR/scrcpy-server" ] || [ "$FORCE_DL" -eq 1 ]; then
  echo "[DL] Fetching scrcpy-server from: $SCRCPY_URL"
  TMP_SRV="$(mktemp "$REPO_DIR/.scrcpy-server.tmp.XXXXXX")"
  if curl -fSL --connect-timeout 15 --retry 2 "$SCRCPY_URL" -o "$TMP_SRV"; then
    if "$PY_BIN" -c "import os, sys; p=sys.argv[1]; b=open(p,'rb').read(2); sys.exit(0 if os.path.getsize(p)>10240 and b==b'PK' else 1)" "$TMP_SRV"; then
      mv "$TMP_SRV" "$REPO_DIR/scrcpy-server"
      chmod 644 "$REPO_DIR/scrcpy-server"
      echo "[OK] scrcpy-server ready: $REPO_DIR/scrcpy-server"
    else
      rm -f "$TMP_SRV"
      echo "[WARN] Downloaded file is not a valid scrcpy-server archive. Set DT4V_SCRCPY_SERVER_URL to a working mirror."
    fi
  else
    rm -f "$TMP_SRV"
    echo "[WARN] Failed to download scrcpy-server. If GitHub is slow/blocked, retry with:"
    echo "       export DT4V_SCRCPY_SERVER_URL=<mirror-url> && bash scripts/setup_android_dsh.sh"
  fi
else
  echo "[OK] scrcpy-server already present: $REPO_DIR/scrcpy-server"
fi

# 5. Optional Python packages (PyAV for single-frame H.264 decode, RapidOCR for YAML text anchors)
if ! "$PY_BIN" -c "import av" >/dev/null 2>&1; then
  echo "[PIP] Installing optional av (falls back to ffmpeg if wheel unavailable)..."
  "$PY_BIN" -m pip install "av>=12.0.0" || echo "[WARN] av install failed; ffmpeg fallback will be used."
fi
if ! "$PY_BIN" -c "import rapidocr_onnxruntime" >/dev/null 2>&1; then
  echo "[PIP] Installing optional rapidocr-onnxruntime for YAML text anchors..."
  "$PY_BIN" -m pip install "rapidocr-onnxruntime>=1.3.20" || echo "[WARN] rapidocr-onnxruntime install failed; VLM grounding still works."
fi

# 6. Create commented .env from .env.example if missing (never overwrite existing .env)
if [ ! -f "$REPO_DIR/.env" ] && [ -f "$REPO_DIR/.env.example" ]; then
  cp "$REPO_DIR/.env.example" "$REPO_DIR/.env"
  echo "[OK] Created .env template (edit .env to uncomment & fill DT4V_L2_* API Key)."
fi

# 7. Transport guidance
echo ""
if [ ! -e /system/bin/app_process ]; then
  echo "[INFO] /system/bin/app_process is not accessible (DSH proot container)."
  echo "       Use Wireless Debugging loopback ADB (zero PC required):"
  echo "       1) Connect to Wi-Fi; on Xiaomi/HyperOS also enable 'USB debugging (Security settings)'."
  echo "       2) Developer Options -> Wireless Debugging -> Pair device with pairing code:"
  echo "          adb pair 127.0.0.1:<pair_port> <6_digit_code>"
  echo "       3) Return to Wireless Debugging main screen for the connection port (different from pair port):"
  echo "          adb connect 127.0.0.1:<connect_port>"
else
  echo "[INFO] /system/bin/app_process accessible; Shizuku rish or ADB can be used."
fi

echo ""
echo "=== Running DT-4V probe ==="
"$PY_BIN" -m src.cli probe
