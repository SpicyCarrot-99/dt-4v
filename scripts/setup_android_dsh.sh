#!/usr/bin/env bash
# DT-4V Android (DSH proot Ubuntu / Termux) idempotent bootstrap script
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

DRY_RUN=0
FORCE_DL=0
for arg in "$@"; do
  case "$arg" in
    --dry-run|--plan)
      DRY_RUN=1
      ;;
    --force)
      FORCE_DL=1
      ;;
    -h|--help)
      echo "Usage: bash scripts/setup_android_dsh.sh [--dry-run|--plan] [--force]"
      exit 0
      ;;
  esac
done

SCRCPY_URL="${DT4V_SCRCPY_SERVER_URL:-https://github.com/Genymobile/scrcpy/releases/download/v3.1/scrcpy-server-v3.1}"
SCRCPY_SHA256="${DT4V_SCRCPY_SERVER_SHA256:-}"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "=== DT-4V Android Bootstrap (DRY-RUN PLAN) ==="
  echo "[PLAN] 1. Check/install system packages: adb, ffmpeg, curl, ca-certificates, python3-venv"
  echo "[PLAN] 2. Create/reuse isolated venv at: $REPO_DIR/.venv"
  echo "[PLAN] 3. Install Python dependencies from requirements-android.txt into .venv (no system Python pollution)"
  echo "[PLAN] 4. Download scrcpy-server (v3.1 default) from: $SCRCPY_URL (atomic temp replace; optional SHA-256 check)"
  echo "[PLAN] 5. Optionally install av / rapidocr-onnxruntime if missing"
  echo "[PLAN] 6. Create .env from .env.example ONLY if .env does not exist (never overwrite user config/DB)"
  echo "[PLAN] 7. Verify core imports, decoder, scrcpy-server, and run 'python -m src.cli probe'"
  echo "[NOTE] System permissions (Wireless Debugging pairing, Xiaomi USB Security Settings) remain user-confirmed."
  exit 0
fi

echo "=== DT-4V Android Bootstrap ==="

# 1. Install system tools (Termux pkg first, then Debian/Ubuntu apt-get)
if [ -n "${TERMUX_VERSION:-}" ] || command -v pkg >/dev/null 2>&1; then
  echo "[ENV] Detected Termux environment."
  pkg update -y || true
  pkg install -y android-tools ffmpeg curl ca-certificates python
elif command -v apt-get >/dev/null 2>&1; then
  echo "[ENV] Detected Debian/Ubuntu (proot/container) environment."
  SUDO=""
  if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  fi
  $SUDO apt-get update
  $SUDO apt-get install -y --no-install-recommends adb ffmpeg curl ca-certificates python3-venv
else
  echo "[WARN] Neither pkg nor apt-get found; ensure adb, ffmpeg, curl, python3 are installed."
fi

# 2. Check whether adb supports Wireless Debugging pairing (adb >= 30)
if command -v adb >/dev/null 2>&1; then
  if ! adb --help 2>&1 | grep -q 'pair'; then
    echo "[WARN] Installed adb ($(adb version | head -n 1)) does not support 'adb pair'."
    echo "       Upgrade to Ubuntu 24.04 (adb>=30), or run 'adb tcpip 5555' once via PC/Shizuku then 'adb connect 127.0.0.1:5555'."
  fi
fi

# 3. Create or reuse isolated .venv (never pollute system managed Python)
if [ ! -x "$REPO_DIR/.venv/bin/python" ]; then
  if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 not found."
    exit 1
  fi
  echo "[VENV] Creating virtual environment at $REPO_DIR/.venv ..."
  python3 -m venv "$REPO_DIR/.venv"
fi
PY_BIN="$REPO_DIR/.venv/bin/python"
echo "[OK] Python venv: $PY_BIN"

# 4. Install Android requirements into .venv
if [ -f "$REPO_DIR/requirements-android.txt" ]; then
  echo "[PIP] Installing requirements-android.txt into .venv ..."
  "$PY_BIN" -m pip install --upgrade pip >/dev/null 2>&1 || true
  "$PY_BIN" -m pip install -r "$REPO_DIR/requirements-android.txt"
fi

# 5. Download scrcpy-server if missing (or --force), with atomic replace
if [ ! -f "$REPO_DIR/scrcpy-server" ] || [ "$FORCE_DL" -eq 1 ]; then
  echo "[DL] Fetching scrcpy-server from: $SCRCPY_URL"
  TMP_SRV="$(mktemp "$REPO_DIR/.scrcpy-server.tmp.XXXXXX")"
  if curl -fSL --connect-timeout 15 --retry 2 "$SCRCPY_URL" -o "$TMP_SRV"; then
    if "$PY_BIN" -c "
import hashlib, os, sys
p = sys.argv[1]
exp = sys.argv[2].strip().lower()
b = open(p, 'rb').read(2)
if os.path.getsize(p) <= 10240 or b != b'PK':
    sys.exit(1)
if exp:
    got = hashlib.sha256(open(p, 'rb').read()).hexdigest().lower()
    if got != exp:
        print(f'SHA-256 mismatch: got {got}, expected {exp}', file=sys.stderr)
        sys.exit(2)
" "$TMP_SRV" "$SCRCPY_SHA256"; then
      mv "$TMP_SRV" "$REPO_DIR/scrcpy-server"
      chmod 644 "$REPO_DIR/scrcpy-server"
      echo "[OK] scrcpy-server ready: $REPO_DIR/scrcpy-server"
    else
      rm -f "$TMP_SRV"
      echo "[ERROR] Downloaded scrcpy-server failed validation. Existing file (if any) untouched."
      exit 2
    fi
  else
    rm -f "$TMP_SRV"
    echo "[ERROR] Failed to download scrcpy-server. Retry with DT4V_SCRCPY_SERVER_URL=<mirror-url>."
    exit 2
  fi
else
  echo "[OK] scrcpy-server already present: $REPO_DIR/scrcpy-server"
fi

# 6. Optional Python packages (PyAV for single-frame H.264 decode, RapidOCR for YAML text anchors)
if ! "$PY_BIN" -c "import av" >/dev/null 2>&1; then
  echo "[PIP] Installing optional av (falls back to ffmpeg if wheel unavailable)..."
  "$PY_BIN" -m pip install "av>=12.0.0" || echo "[WARN] av install failed; ffmpeg fallback will be used."
fi
if ! "$PY_BIN" -c "import rapidocr_onnxruntime" >/dev/null 2>&1; then
  echo "[PIP] Installing optional rapidocr-onnxruntime for YAML text anchors..."
  "$PY_BIN" -m pip install "rapidocr-onnxruntime>=1.3.20" || echo "[WARN] rapidocr-onnxruntime install failed; VLM grounding still works."
fi

# 7. Create commented .env from .env.example ONLY if missing (never overwrite user config)
if [ ! -f "$REPO_DIR/.env" ] && [ -f "$REPO_DIR/.env.example" ]; then
  cp "$REPO_DIR/.env.example" "$REPO_DIR/.env"
  echo "[OK] Created .env template (not needed for current-chat tools.agent_step; edit only for autonomous VLM)."
fi

# 8. Strict post-install verification (fail non-zero if runtime/decoder/server is missing)
"$PY_BIN" -c "
import importlib, os, shutil, sys
for mod in ('cv2', 'numpy', 'yaml', 'PIL', 'openai'):
    importlib.import_module(mod)
has_av = importlib.util.find_spec('av') is not None
has_ffmpeg = shutil.which('ffmpeg') is not None
if not (has_av or has_ffmpeg):
    print('[ERROR] Neither PyAV (av) nor ffmpeg decoder is available.', file=sys.stderr)
    sys.exit(3)
srv = os.path.join(os.getcwd(), 'scrcpy-server')
if not os.path.isfile(srv):
    print('[ERROR] scrcpy-server is missing.', file=sys.stderr)
    sys.exit(4)
"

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
