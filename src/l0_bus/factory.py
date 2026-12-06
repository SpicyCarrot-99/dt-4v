"""L0 Bus Transport Factory: auto-selects ADB (PC) or Shizuku (on-device)."""
from __future__ import annotations

from typing import Optional, Tuple

from src.l0_bus.interfaces import ProtocolBus, TouchBus, VideoSource
from src.l0_bus.protocol_bridge import AdbProtocolBridge
from src.l0_bus.scrcpy_pipe import ScrcpyVideoPipe, list_online_adb_devices
from src.l0_bus.shizuku_bus import (
    ShizukuProtocolBridge,
    ShizukuScrcpyPipe,
    find_rish_executable,
    is_android_host,
    is_app_process_accessible,
    probe_shizuku_environment,
)
from src.l0_bus.touch_injector import ScrcpyTouchInjector


def resolve_transport(mode: str = "auto") -> str:
    m = (mode or "auto").strip().lower()
    if m in ("adb", "shizuku"):
        return m
    if is_android_host() and is_app_process_accessible() and find_rish_executable():
        # A visible app_process/rish does not imply it can run inside proot.
        # Only prefer Shizuku after a successful shell identity probe.
        if probe_shizuku_environment().get("rish_ready"):
            return "shizuku"
    return "adb"


def create_l0_bus(
    transport: str = "auto",
    serial: Optional[str] = None,
    max_size: int = 1280,
    max_fps: int = 60,
) -> Tuple[VideoSource, TouchBus, ProtocolBus, str]:
    resolved = resolve_transport(transport)
    if resolved == "shizuku":
        video: VideoSource = ShizukuScrcpyPipe(max_size=max_size, max_fps=max_fps)
        proto: ProtocolBus = ShizukuProtocolBridge()
    else:
        if serial is None:
            online = list_online_adb_devices()
            if online:
                serial = online[0]
        video = ScrcpyVideoPipe(serial=serial, max_size=max_size, max_fps=max_fps)
        proto = AdbProtocolBridge(serial=serial)

    touch: TouchBus = ScrcpyTouchInjector(lambda: video.control_socket, video.get_resolution)
    return video, touch, proto, resolved
