"""Lightweight ADB Intent launcher & foreground package/activity probe."""
from __future__ import annotations

import re
import subprocess
import time
from typing import Dict, List, Optional, Tuple

from src.common.types import ForegroundApp
from src.l0_bus.interfaces import ProtocolBus
from src.l0_bus.scrcpy_pipe import find_adb_executable


def build_intent_shell_args(uri_or_component: str) -> List[str]:
    """Build Android shell am/monkey arguments for Intent shortcut."""
    target = uri_or_component.strip()
    if not target:
        return []
    if "://" in target:
        return ["am", "start", "-a", "android.intent.action.VIEW", "-d", target]
    if "/" in target:
        return ["am", "start", "-n", target]
    if target.startswith("android.") or ".action." in target:
        return ["am", "start", "-a", target]
    return ["monkey", "-p", target, "-c", "android.intent.category.LAUNCHER", "1"]


def parse_foreground_app_from_dumpsys(win_out: str, act_out: str = "") -> ForegroundApp:
    """Parse foreground (package, activity) from dumpsys window/activity output."""
    m = re.search(r"mCurrentFocus=Window\{[^\s]+\s+u\d+\s+([^\s/]+)/([^\s\}]+)", win_out)
    if not m:
        m = re.search(r"mFocusedApp=ActivityRecord\{[^\s]+\s+u\d+\s+([^\s/]+)/([^\s\}]+)", win_out)
    if not m and act_out:
        m = re.search(
            r"(?:mResumedActivity|topResumedActivity)[=:]\s*ActivityRecord\{[^\s]+\s+u\d+\s+([^\s/]+)/([^\s\}]+)",
            act_out,
        )
    return ForegroundApp(package=m.group(1), activity=m.group(2)) if m else ForegroundApp(package="unknown")


_ANDROID_PKG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z0-9_]+)+$")


def is_valid_android_package(package: str) -> bool:
    """Validate Android package name against strict whitelist."""
    return bool(package and _ANDROID_PKG_RE.match(package))


def parse_app_version_from_dumpsys(out: str) -> str:
    """Parse versionName and versionCode from `dumpsys package <pkg>` output."""
    if not out:
        return ""
    idx = out.find("Hidden system packages:")
    if idx != -1:
        out = out[:idx]

    ver_name = ""
    for m in re.finditer(r"versionName=([^\s\r\n]+)", out):
        cand = m.group(1).strip()
        if cand and cand.lower() != "null":
            ver_name = cand
            break

    ver_code = ""
    m_code = re.search(r"versionCode=(\d+)", out)
    if m_code:
        ver_code = m_code.group(1)

    if ver_name and ver_code:
        return f"{ver_name}({ver_code})"
    return ver_name or ver_code or ""


def normalize_device_serial(raw: str) -> str:
    """Normalize device serial from getprop output."""
    val = (raw or "").strip()
    if not val or val.lower() == "unknown":
        return ""
    return val


class AdbProtocolBridge(ProtocolBus):
    """Non-hot-path protocol bridge for Intent shortcuts and foreground app queries."""

    def __init__(
        self,
        serial: Optional[str] = None,
        adb_path: Optional[str] = None,
        cache_ttl_s: float = 0.2,
        failure_cache_ttl_s: float = 30.0,
    ) -> None:
        self.serial = serial
        self.adb_path = adb_path or find_adb_executable()
        self.cache_ttl_s = cache_ttl_s
        self.failure_cache_ttl_s = failure_cache_ttl_s
        self._last_fg: Optional[ForegroundApp] = None
        self._last_fg_ts: float = 0.0
        self._app_version_cache: Dict[str, Tuple[str, float]] = {}
        self._device_id_cache: Optional[Tuple[str, float]] = None

    def _adb_shell(self, *args: str, timeout: float = 3.0) -> str:
        if not self.adb_path:
            return ""
        cmd = [self.adb_path]
        if self.serial:
            cmd.extend(["-s", self.serial])
        cmd.append("shell")
        cmd.extend(args)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            return proc.stdout or ""
        except Exception:
            return ""

    def launch_intent(self, uri_or_component: str) -> bool:
        args = build_intent_shell_args(uri_or_component)
        if not args:
            return False
        out = self._adb_shell(*args)
        return "Error" not in out and "Exception" not in out

    def get_foreground_app(self) -> ForegroundApp:
        now = time.perf_counter()
        if self._last_fg is not None and (now - self._last_fg_ts) < self.cache_ttl_s:
            return self._last_fg

        out = self._adb_shell("dumpsys", "window", "displays")
        fg = parse_foreground_app_from_dumpsys(out)
        if fg.package == "unknown":
            out2 = self._adb_shell("dumpsys", "activity", "activities")
            fg = parse_foreground_app_from_dumpsys(out, out2)

        self._last_fg = fg
        self._last_fg_ts = now
        return fg

    def get_app_version(self, package: str) -> str:
        if not is_valid_android_package(package):
            return ""
        now = time.perf_counter()
        cached = self._app_version_cache.get(package)
        if cached is not None:
            ver, ts = cached
            if ver:
                return ver
            if (now - ts) < self.failure_cache_ttl_s:
                return ""

        out = self._adb_shell("dumpsys", "package", package, timeout=3.0)
        ver = parse_app_version_from_dumpsys(out)
        self._app_version_cache[package] = (ver, now)
        return ver

    def get_device_id(self) -> str:
        now = time.perf_counter()
        if self._device_id_cache is not None:
            dev, ts = self._device_id_cache
            if dev:
                return dev
            if (now - ts) < self.failure_cache_ttl_s:
                return ""

        out = self._adb_shell("getprop", "ro.serialno", timeout=3.0)
        dev = normalize_device_serial(out)
        self._device_id_cache = (dev, now)
        return dev
