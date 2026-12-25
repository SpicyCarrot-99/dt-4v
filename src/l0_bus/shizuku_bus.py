"""Shizuku (rish) on-device L0 transport: zero-PC AF_UNIX scrcpy-server + ProtocolBus."""
from __future__ import annotations

from collections import deque
import os
import random
import shlex
import shutil
import socket
import struct
import subprocess
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Deque, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import numpy as np

from src.common.types import ForegroundApp, FramePacket
from src.l0_bus.interfaces import ProtocolBus, VideoSource
from src.l0_bus.protocol_bridge import (
    build_intent_shell_args,
    launch_receipt_ok,
    is_valid_android_package,
    normalize_device_serial,
    parse_app_version_from_dumpsys,
    parse_foreground_app_from_dumpsys,
    parse_unique_focused_window,
)
from src.l0_bus.ring_buffer import LatestFrameRingBuffer
from src.l0_bus.scrcpy_pipe import (
    H264StreamDecoder,
    _recv_exact,
    detect_scrcpy_server_version,
    find_scrcpy_server,
    parse_scrcpy_version,
    read_video_handshake,
)


def _rish_env() -> Dict[str, str]:
    env = dict(os.environ)
    app_id = env.get("DT4V_RISH_APP_ID", "").strip()
    if app_id:
        env["RISH_APPLICATION_ID"] = app_id
    elif "RISH_APPLICATION_ID" not in env and env.get("TERMUX_VERSION"):
        env["RISH_APPLICATION_ID"] = "com.termux"
    return env


def is_app_process_accessible() -> bool:
    """Return True when Android /system/bin/app_process is directly accessible (Termux/native)."""
    return os.path.exists("/system/bin/app_process")


def is_android_host() -> bool:
    """Detect whether DT-4V is running directly on an Android device (Termux / DSH)."""
    return (
        os.path.exists("/system/bin/app_process")
        or bool(os.environ.get("TERMUX_VERSION"))
        or os.path.exists("/etc/dsh-app/runtime.json")
    )


def find_rish_executable() -> str:
    env_rish = os.environ.get("DT4V_RISH_BIN", "").strip()
    if env_rish and os.path.isfile(env_rish):
        return env_rish
    found = shutil.which("rish")
    if found:
        return found
    candidates = [
        os.path.expanduser("~/.dsh/bin/rish"),
        os.path.join(os.environ.get("PREFIX", ""), "bin", "rish"),
        "/data/local/tmp/rish",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return ""


def probe_shizuku_environment() -> Dict[str, Any]:
    on_android = is_android_host()
    rish_path = find_rish_executable()
    rish_ready = False
    uid_info = ""
    if rish_path:
        try:
            proc = subprocess.run(
                [rish_path, "-c", "id"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_rish_env(),
                timeout=3.0,
            )
            uid_info = (proc.stdout or proc.stderr or "").strip()
            rish_ready = proc.returncode == 0 and ("uid=2000" in uid_info or "uid=0" in uid_info)
        except Exception as exc:
            uid_info = str(exc)

    pyav_ok = False
    try:
        import av  # noqa: F401
        pyav_ok = True
    except Exception:
        pyav_ok = False

    return {
        "on_android": on_android,
        "app_process_accessible": is_app_process_accessible(),
        "rish_path": rish_path,
        "rish_ready": rish_ready,
        "uid_info": uid_info,
        "scrcpy_server_path": find_scrcpy_server(""),
        "pyav_available": pyav_ok,
        "ffmpeg_path": shutil.which("ffmpeg") or "",
    }


def _connect_abstract_unix(socket_name: str, timeout: float = 1.0) -> socket.socket:
    """Connect to Linux/Android abstract UNIX domain socket (\\0<name>)."""
    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None:
        raise OSError("AF_UNIX abstract sockets are only supported on Android/Linux hosts.")
    sock = socket.socket(af_unix, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    sock.connect("\x00" + socket_name)
    return sock


class ShizukuProtocolBridge(ProtocolBus):
    """On-device ProtocolBus using Shizuku rish (zero adb)."""

    def __init__(
        self,
        rish_path: Optional[str] = None,
        cache_ttl_s: float = 0.2,
        failure_cache_ttl_s: float = 30.0,
        runner: Optional[Callable[[List[str], float], str]] = None,
    ) -> None:
        self.rish_path = rish_path if rish_path is not None else find_rish_executable()
        self.cache_ttl_s = cache_ttl_s
        self.failure_cache_ttl_s = failure_cache_ttl_s
        self._runner = runner
        self._last_fg: Optional[ForegroundApp] = None
        self._last_fg_ts: float = 0.0
        self._app_version_cache: Dict[str, Tuple[str, float]] = {}
        self._device_id_cache: Optional[Tuple[str, float]] = None

    def _rish_shell(self, *args: str, timeout: float = 3.0, launch: bool = False) -> str:
        if self._runner is not None:
            return self._runner(list(args), timeout)
        if not self.rish_path:
            return ""
        cmd_str = " ".join(shlex.quote(a) for a in args)
        try:
            proc = subprocess.run(
                [self.rish_path, "-c", cmd_str],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_rish_env(),
                timeout=timeout,
            )
            if launch:
                if proc.returncode != 0:
                    return ""
                return (proc.stdout or "") + "\n" + (proc.stderr or "")
            return proc.stdout or ""
        except Exception:
            return ""

    def launch_intent(self, uri_or_component: str) -> bool:
        args = build_intent_shell_args(uri_or_component)
        if not args:
            return False
        out = self._rish_shell(*args, launch=True)
        return launch_receipt_ok(args, out)

    def get_foreground_app_fresh(self) -> ForegroundApp:
        """Re-read the focused window, without the TTL cache or resumed-activity fallback."""
        return parse_unique_focused_window(self._rish_shell("dumpsys", "window", "displays"))

    def get_foreground_app(self) -> ForegroundApp:
        now = time.perf_counter()
        if self._last_fg is not None and (now - self._last_fg_ts) < self.cache_ttl_s:
            return self._last_fg

        out = self._rish_shell("dumpsys", "window", "displays")
        fg = parse_foreground_app_from_dumpsys(out)
        if fg.package == "unknown":
            out2 = self._rish_shell("dumpsys", "activity", "activities")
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

        out = self._rish_shell("dumpsys", "package", package, timeout=3.0)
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

        out = self._rish_shell("getprop", "ro.serialno", timeout=3.0)
        dev = normalize_device_serial(out)
        self._device_id_cache = (dev, now)
        return dev


class ShizukuScrcpyPipe(VideoSource):
    """On-device headless scrcpy-server via Shizuku rish + direct AF_UNIX abstract socket."""

    DEVICE_SERVER_PATH = "/data/local/tmp/scrcpy-server.jar"

    def __init__(
        self,
        max_size: int = 1280,
        max_fps: int = 60,
        bit_rate: int = 4_000_000,
        rish_path: Optional[str] = None,
        server_path: Optional[str] = None,
        server_version: Optional[str] = None,
        socket_connector: Optional[Callable[[str, float], socket.socket]] = None,
    ) -> None:
        self.max_size = max_size
        self.max_fps = max_fps
        self.bit_rate = bit_rate
        self.rish_path = rish_path if rish_path is not None else find_rish_executable()
        self.server_path = server_path if server_path is not None else find_scrcpy_server("")
        self.server_version = server_version or detect_scrcpy_server_version(self.server_path)
        _, self._proto_major = parse_scrcpy_version(f"scrcpy {self.server_version}")
        self._socket_connector = socket_connector or _connect_abstract_unix

        self.ring_buffer = LatestFrameRingBuffer()
        self._decoder = H264StreamDecoder()
        self._width: int = 0
        self._height: int = 0
        self._device_name: str = ""
        self._is_v5_stream: bool = False

        self._server_proc: Optional[subprocess.Popen] = None
        self._video_sock: Optional[socket.socket] = None
        self._control_sock: Optional[socket.socket] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._log_thread: Optional[threading.Thread] = None
        self._ctrl_drain_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._scid = f"{random.randint(1, 0x7FFFFFFF):08x}"
        self.server_logs: Deque[str] = deque(maxlen=50)
        self.last_error: str = ""

    @property
    def control_socket(self) -> Optional[socket.socket]:
        return self._control_sock

    def get_resolution(self) -> Tuple[int, int]:
        return self._width, self._height

    def get_latest_frame(self) -> Optional[FramePacket]:
        return self.ring_buffer.get_latest()

    def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]:
        return self.ring_buffer.wait_for_frame(after_seq=after_seq, timeout=timeout)

    def _connect_sockets(self, socket_name: str) -> None:
        for _ in range(40):
            if self._stop_event.is_set():
                return
            try:
                vs = self._socket_connector(socket_name, 1.0)
                dummy = vs.recv(1)
                if dummy:
                    self._video_sock = vs
                    break
                vs.close()
            except OSError:
                pass
            self._stop_event.wait(0.1)

        if self._video_sock is None:
            logs = " | ".join(self.server_logs)
            raise RuntimeError(f"Timed out connecting to Shizuku scrcpy socket. Logs: {logs}")

        self._video_sock.settimeout(5.0)
        self._control_sock = self._socket_connector(socket_name, 2.0)
        self._device_name, self._width, self._height, self._is_v5_stream = read_video_handshake(self._video_sock)
        self._decoder.set_dimensions(self._width, self._height)
        self._video_sock.settimeout(None)

        self._ctrl_drain_thread = threading.Thread(
            target=self._drain_control_socket, name="dt4v-shizuku-ctrl-drain", daemon=True
        )
        self._ctrl_drain_thread.start()
        self._reader_thread = threading.Thread(target=self._read_loop, name="dt4v-shizuku-video", daemon=True)
        self._reader_thread.start()

    def start(self) -> None:
        if not self.rish_path:
            raise RuntimeError("Shizuku rish not found. Export rish from Shizuku App or set DT4V_RISH_BIN.")
        if not self.server_path or not os.path.isfile(self.server_path):
            raise RuntimeError("scrcpy-server not found. Set DT4V_SCRCPY_SERVER.")

        self._stop_event.clear()
        self.last_error = ""
        self.server_logs.clear()

        # Stream scrcpy-server bytes via rish stdin (works across proot / Termux boundaries)
        with open(self.server_path, "rb") as f:
            jar_bytes = f.read()
        cp_proc = subprocess.run(
            [self.rish_path, "-c", f"cat > {self.DEVICE_SERVER_PATH} && chmod 644 {self.DEVICE_SERVER_PATH}"],
            input=jar_bytes,
            capture_output=True,
            env=_rish_env(),
            timeout=10.0,
        )
        if cp_proc.returncode != 0:
            err_msg = (cp_proc.stderr or cp_proc.stdout or b"").decode("utf-8", errors="replace")
            raise RuntimeError(f"Failed to stage scrcpy-server via rish: {err_msg}")

        meta_opt = "send_stream_meta=true" if self._proto_major >= 4 else "send_codec_meta=true"
        repeat_opt = " video_codec_options=repeat-previous-frame-after:long=100000" if self._decoder.backend == "ffmpeg" else ""
        server_cmd = (
            f"CLASSPATH={self.DEVICE_SERVER_PATH} app_process / com.genymobile.scrcpy.Server "
            f"{self.server_version} scid={self._scid} tunnel_forward=true audio=false video=true control=true "
            f"video_codec=h264 max_size={self.max_size} max_fps={self.max_fps} video_bit_rate={self.bit_rate} "
            f"send_device_meta=true {meta_opt} send_frame_meta=true send_dummy_byte=true cleanup=true log_level=info{repeat_opt}"
        )
        self._server_proc = subprocess.Popen(
            [self.rish_path, "-c", server_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=_rish_env(),
        )
        self._log_thread = threading.Thread(target=self._collect_server_logs, name="dt4v-shizuku-log", daemon=True)
        self._log_thread.start()

        self._connect_sockets(f"scrcpy_{self._scid}")

    def _collect_server_logs(self) -> None:
        proc = self._server_proc
        if proc is None or proc.stdout is None:
            return
        try:
            for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    self.server_logs.append(line)
        except Exception:
            pass

    def _drain_control_socket(self) -> None:
        sock = self._control_sock
        if sock is None:
            return
        while not self._stop_event.is_set():
            try:
                sock.settimeout(0.2)
                data = sock.recv(4096)
                if not data:
                    break
            except socket.timeout:
                continue
            except OSError:
                break

    def _read_loop(self) -> None:
        assert self._video_sock is not None
        while not self._stop_event.is_set():
            try:
                header = _recv_exact(self._video_sock, 12)
                pts_flags, size = struct.unpack(">QI", header)
                if self._is_v5_stream:
                    if pts_flags & (1 << 63):
                        _, w, h = struct.unpack(">III", header)
                        self._width, self._height = int(w), int(h)
                        self._decoder.set_dimensions(self._width, self._height)
                        continue
                    is_config = bool(pts_flags & (1 << 62))
                else:
                    is_config = bool(pts_flags & (1 << 63))

                payload = _recv_exact(self._video_sock, size)
                bgr = self._decoder.decode(payload, is_config=is_config)
                if bgr is not None:
                    self._width, self._height = self._decoder.width, self._decoder.height
                    self.ring_buffer.push(bgr, source="shizuku")
            except Exception as exc:
                if not self._stop_event.is_set():
                    self.last_error = f"{type(exc).__name__}: {exc}"
                break

    def stop(self) -> None:
        self._stop_event.set()
        self._decoder.close()
        for sock in (self._video_sock, self._control_sock):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        self._video_sock = None
        self._control_sock = None
        if self._server_proc is not None:
            try:
                self._server_proc.terminate()
            except Exception:
                pass
            self._server_proc = None
        if self.rish_path:
            try:
                subprocess.run(
                    [self.rish_path, "-c", f"pkill -f 'scid={self._scid}' || true"],
                    capture_output=True,
                    env=_rish_env(),
                    timeout=2.0,
                )
            except Exception:
                pass
