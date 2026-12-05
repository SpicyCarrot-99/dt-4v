"""Lightweight ADB Intent launcher & foreground package/activity probe."""
from __future__ import annotations

import re
import subprocess
import time
from typing import List, Optional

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


class AdbProtocolBridge(ProtocolBus):
    """Non-hot-path protocol bridge for Intent shortcuts and foreground app queries."""

    def __init__(
        self,
        serial: Optional[str] = None,
        adb_path: Optional[str] = None,
        cache_ttl_s: float = 0.2,
    ) -> None:
        self.serial = serial
        self.adb_path = adb_path or find_adb_executable()
        self.cache_ttl_s = cache_ttl_s
        self._last_fg: Optional[ForegroundApp] = None
        self._last_fg_ts: float = 0.0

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
