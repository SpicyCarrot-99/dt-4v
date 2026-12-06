"""Headless scrcpy-server (v2/v3/v4/v5) + PyAV H.264 decoder into LatestFrameRingBuffer."""
from __future__ import annotations

from collections import deque
import glob
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
from typing import TYPE_CHECKING, Deque, List, Optional, Tuple

try:
    import av  # type: ignore
except ImportError:
    av = None  # type: ignore

if TYPE_CHECKING:
    import numpy as np

from src.common.types import EnvProbeReport, FramePacket
from src.l0_bus.interfaces import VideoSource
from src.l0_bus.ring_buffer import LatestFrameRingBuffer


def _run_cmd(cmd: List[str], timeout: float = 4.0) -> Tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        return proc.returncode, out.strip()
    except Exception as exc:
        return 1, str(exc)


def find_adb_executable() -> str:
    found = shutil.which("adb")
    if found:
        return found
    candidates = glob.glob(
        os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Google.PlatformTools*\platform-tools\adb.exe")
    )
    return candidates[0] if candidates else ""


def list_online_adb_devices(adb_path: str = "") -> List[str]:
    """Return serials of online ADB devices (status == 'device', excluding offline/unauthorized)."""
    exe = adb_path or find_adb_executable()
    if not exe:
        return []
    _, dev_out = _run_cmd([exe, "devices"])
    devices: List[str] = []
    for line in dev_out.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            devices.append(parts[0])
    return devices


def find_scrcpy_executable() -> str:
    found = shutil.which("scrcpy")
    if found:
        return found
    patterns = [
        os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\*scrcpy*\**\scrcpy.exe"),
        os.path.expandvars(r"%USERPROFILE%\scoop\apps\scrcpy\current\scrcpy.exe"),
        r"C:\ProgramData\chocolatey\bin\scrcpy.exe",
    ]
    for pat in patterns:
        hits = glob.glob(pat, recursive=True)
        if hits:
            return hits[0]
    return ""


def find_scrcpy_server(scrcpy_path: str = "") -> str:
    env_srv = os.environ.get("DT4V_SCRCPY_SERVER", "").strip()
    if env_srv and os.path.isfile(env_srv):
        return env_srv
    if scrcpy_path:
        sibling = os.path.join(os.path.dirname(scrcpy_path), "scrcpy-server")
        if os.path.isfile(sibling):
            return sibling
    local_srv = os.path.join(os.getcwd(), "scrcpy-server")
    if os.path.isfile(local_srv):
        return local_srv
    return ""


def detect_scrcpy_server_version(server_path: str = "", scrcpy_exe: str = "") -> str:
    """Detect scrcpy-server version from env, path, scrcpy CLI, or embedded dex string."""
    env_ver = os.environ.get("DT4V_SCRCPY_VERSION", "").strip()
    if env_ver:
        return env_ver
    if server_path:
        m = re.search(r"scrcpy[^\\/]*?v?(\d+\.\d+(?:\.\d+)?)", server_path, re.IGNORECASE)
        if m:
            return m.group(1)
    if scrcpy_exe:
        _, out = _run_cmd([scrcpy_exe, "--version"])
        ver, _ = parse_scrcpy_version(out)
        if ver:
            return ver
    if server_path and os.path.isfile(server_path):
        try:
            import zipfile
            with zipfile.ZipFile(server_path) as zf:
                dex = zf.read("classes.dex")
            m_dex = re.search(rb"The server version \(([0-9]+\.[0-9]+(?:\.[0-9]+)?)\) does not match", dex)
            if m_dex:
                return m_dex.group(1).decode("ascii")
            for cand in ("5.0.1", "5.0", "3.1", "3.0", "2.7", "2.4"):
                if cand.encode("ascii") in dex:
                    return cand
        except Exception:
            pass
    return "3.1"


def parse_scrcpy_version(version_output: str) -> Tuple[str, int]:
    m = re.search(r"scrcpy\s+v?(\d+)\.(\d+)(?:\.(\d+))?", version_output, re.IGNORECASE)
    if not m:
        return "", 3
    ver = ".".join(p for p in m.groups() if p is not None)
    return ver, int(m.group(1))


def _alloc_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def probe_l0_environment() -> EnvProbeReport:
    adb_path = find_adb_executable()
    adb_ver = ""
    devices: List[str] = []
    if adb_path:
        _, out = _run_cmd([adb_path, "version"])
        adb_ver = out.splitlines()[0] if out else ""
        devices = list_online_adb_devices(adb_path)

    scrcpy_path = find_scrcpy_executable()
    scrcpy_ver = ""
    proto_major = 3
    if scrcpy_path:
        _, s_out = _run_cmd([scrcpy_path, "--version"])
        scrcpy_ver, proto_major = parse_scrcpy_version(s_out)

    server_path = find_scrcpy_server(scrcpy_path)
    if server_path and not scrcpy_ver:
        scrcpy_ver = detect_scrcpy_server_version(server_path, scrcpy_path)
        _, proto_major = parse_scrcpy_version(f"scrcpy {scrcpy_ver}")

    providers: List[str] = []
    cuda_ok = False
    try:
        import onnxruntime as ort
        providers = list(ort.get_available_providers())
        cuda_ok = "CUDAExecutionProvider" in providers
    except Exception:
        providers = []

    return EnvProbeReport(
        python_version=sys.version.split()[0],
        adb_path=adb_path,
        adb_version=adb_ver,
        devices=devices,
        scrcpy_path=scrcpy_path,
        scrcpy_version=scrcpy_ver,
        scrcpy_server_path=server_path,
        scrcpy_protocol_major=proto_major,
        onnx_providers=providers,
        cuda_available=cuda_ok,
    )


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError(f"Socket closed while reading {n} bytes (got {len(buf)})")
        buf.extend(chunk)
    return bytes(buf)


def read_video_handshake(sock: socket.socket) -> Tuple[str, int, int, bool]:
    """Read 64B device_name + codec/size meta supporting both scrcpy v2/v3 and v4/v5."""
    raw_name = _recv_exact(sock, 64)
    device_name = raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    _codec_id = _recv_exact(sock, 4)
    w0, w1 = struct.unpack(">II", _recv_exact(sock, 8))
    if w0 == 0x80000000:
        # scrcpy v4/v5: first 12B meta packet is [0x80000000, width, height]
        (w2,) = struct.unpack(">I", _recv_exact(sock, 4))
        return device_name, int(w1), int(w2), True
    # scrcpy v2/v3: [codec_id(4B), width(4B), height(4B)]
    return device_name, int(w0), int(w1), False


def _is_annexb_config_only(payload: bytes) -> bool:
    """Fallback check: True if Annex-B payload contains only SPS(7)/PPS(8) NALs."""
    idx = 0
    has_cfg = False
    n = len(payload)
    while idx < n - 4:
        if payload[idx : idx + 4] == b"\x00\x00\x00\x01":
            nal_type = payload[idx + 4] & 0x1F
            if nal_type in (7, 8):
                has_cfg = True
            elif nal_type in (1, 5):
                return False
            idx += 4
        elif payload[idx : idx + 3] == b"\x00\x00\x01":
            nal_type = payload[idx + 3] & 0x1F
            if nal_type in (7, 8):
                has_cfg = True
            elif nal_type in (1, 5):
                return False
            idx += 3
        else:
            idx += 1
    return has_cfg


class H264StreamDecoder:
    """Reusable H.264 Annex-B decoder (prefers PyAV SLICE mode, falls back to non-blocking ffmpeg pipe)."""

    def __init__(self, preferred_backend: str = "auto") -> None:
        self._pending_config: Optional[bytes] = None
        self.width: int = 0
        self.height: int = 0
        self._ffmpeg_proc: Optional[subprocess.Popen] = None
        self._ffmpeg_thread: Optional[threading.Thread] = None
        self._ffmpeg_cond = threading.Condition()
        self._ffmpeg_latest: Optional[np.ndarray] = None
        self._ffmpeg_seq: int = 0
        self._codec_ctx = None

        use_pyav = (preferred_backend in ("auto", "pyav")) and (av is not None)
        if use_pyav:
            self.backend = "pyav"
            self._codec_ctx = av.CodecContext.create("h264", "r")
            self._codec_ctx.thread_type = "SLICE"
        else:
            ffmpeg_bin = shutil.which("ffmpeg")
            if not ffmpeg_bin:
                raise RuntimeError("Neither PyAV (av) nor ffmpeg is installed.")
            self.backend = "ffmpeg"
            self._ffmpeg_bin = ffmpeg_bin

    def set_dimensions(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            return
        if (width, height) != (self.width, self.height):
            self.width, self.height = int(width), int(height)
            self._restart_ffmpeg()

    def _ffmpeg_reader(self, proc: subprocess.Popen, w: int, h: int) -> None:
        import numpy as np

        frame_bytes = w * h * 3
        stdout = proc.stdout
        if stdout is None:
            return
        while True:
            buf = bytearray()
            while len(buf) < frame_bytes:
                chunk = stdout.read(frame_bytes - len(buf))
                if not chunk:
                    return
                buf.extend(chunk)
            arr = np.frombuffer(bytes(buf), dtype=np.uint8).reshape((h, w, 3)).copy()
            with self._ffmpeg_cond:
                self._ffmpeg_latest = arr
                self._ffmpeg_seq += 1
                self._ffmpeg_cond.notify_all()

    def _restart_ffmpeg(self) -> None:
        if self.backend != "ffmpeg":
            return
        self.close()
        if self.width <= 0 or self.height <= 0:
            return
        proc = subprocess.Popen(
            [
                self._ffmpeg_bin,
                "-loglevel",
                "error",
                "-fflags",
                "nobuffer",
                "-probesize",
                "32",
                "-analyzeduration",
                "0",
                "-threads",
                "1",
                "-flags",
                "low_delay",
                "-f",
                "h264",
                "-i",
                "pipe:0",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-flush_packets",
                "1",
                "pipe:1",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._ffmpeg_proc = proc
        self._ffmpeg_thread = threading.Thread(
            target=self._ffmpeg_reader, args=(proc, self.width, self.height), daemon=True
        )
        self._ffmpeg_thread.start()

    def decode(self, payload: bytes, is_config: bool = False) -> Optional[np.ndarray]:
        if is_config or _is_annexb_config_only(payload):
            self._pending_config = payload
            return None
        if self._pending_config is not None:
            payload = self._pending_config + payload
            self._pending_config = None

        if self.backend == "pyav":
            packet = av.Packet(payload)
            frames = self._codec_ctx.decode(packet)
            latest_bgr: Optional[np.ndarray] = None
            for frm in frames:
                latest_bgr = frm.to_ndarray(format="bgr24")
                self.height, self.width = latest_bgr.shape[:2]
            return latest_bgr

        if self._ffmpeg_proc is None:
            self._restart_ffmpeg()
        if self._ffmpeg_proc is None or self._ffmpeg_proc.stdin is None:
            return None

        prev_seq = self._ffmpeg_seq
        self._ffmpeg_proc.stdin.write(payload)
        self._ffmpeg_proc.stdin.flush()
        with self._ffmpeg_cond:
            if self._ffmpeg_seq == prev_seq:
                self._ffmpeg_cond.wait(timeout=1.0 if prev_seq == 0 else 0.05)
            return self._ffmpeg_latest if self._ffmpeg_seq > prev_seq else None

    def close(self) -> None:
        if self._ffmpeg_proc is not None:
            try:
                if self._ffmpeg_proc.stdin:
                    self._ffmpeg_proc.stdin.close()
                self._ffmpeg_proc.terminate()
            except Exception:
                pass
            self._ffmpeg_proc = None


class ScrcpyVideoPipe(VideoSource):
    """Direct headless scrcpy-server (v2/v3/v4/v5) + PyAV H.264 stream into LatestFrameRingBuffer."""

    DEVICE_SERVER_PATH = "/data/local/tmp/scrcpy-server.jar"

    def __init__(
        self,
        serial: Optional[str] = None,
        max_size: int = 1280,
        max_fps: int = 60,
        bit_rate: int = 4_000_000,
        local_port: int = 0,
        adb_path: Optional[str] = None,
        server_path: Optional[str] = None,
        server_version: Optional[str] = None,
        auto_reconnect: bool = False,
        max_reconnect_attempts: int = 3,
        reconnect_backoff_s: float = 0.5,
    ) -> None:
        self.serial = serial
        self.max_size = max_size
        self.max_fps = max_fps
        self.bit_rate = bit_rate
        self.local_port = local_port if local_port > 0 else _alloc_free_port()

        self.adb_path = adb_path or find_adb_executable()
        scrcpy_exe = find_scrcpy_executable()
        self.server_path = server_path or find_scrcpy_server(scrcpy_exe)
        self.server_version = server_version or detect_scrcpy_server_version(self.server_path, scrcpy_exe)
        _, self._proto_major = parse_scrcpy_version(f"scrcpy {self.server_version}")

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
        self.auto_reconnect = bool(auto_reconnect)
        self.max_reconnect_attempts = max(0, int(max_reconnect_attempts))
        self.reconnect_backoff_s = max(0.0, float(reconnect_backoff_s))
        self.reconnect_count: int = 0
        self._reconnect_hook: Optional[Callable[[], bool]] = None
        self._scid = f"{random.randint(1, 0x7FFFFFFF):08x}"
        self.server_logs: Deque[str] = deque(maxlen=50)
        self.last_error: str = ""

    def _adb_cmd(self, *args: str) -> List[str]:
        base = [self.adb_path]
        if self.serial:
            base.extend(["-s", self.serial])
        base.extend(args)
        return base

    @property
    def control_socket(self) -> Optional[socket.socket]:
        return self._control_sock

    @property
    def is_connected(self) -> bool:
        return (
            not self._stop_event.is_set()
            and self._video_sock is not None
            and self._control_sock is not None
        )

    def get_resolution(self) -> Tuple[int, int]:
        return self._width, self._height

    def get_latest_frame(self) -> Optional[FramePacket]:
        return self.ring_buffer.get_latest()

    def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]:
        return self.ring_buffer.wait_for_frame(after_seq=after_seq, timeout=timeout)

    def decode_h264_packet(self, payload: bytes, is_config: bool = False) -> Optional[np.ndarray]:
        """Decode an H.264 Annex-B packet via H264StreamDecoder into BGR ndarray."""
        bgr = self._decoder.decode(payload, is_config=is_config)
        if bgr is not None:
            self._width, self._height = self._decoder.width, self._decoder.height
        return bgr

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

    def start(self) -> None:
        if not self.adb_path:
            raise RuntimeError("adb executable not found. Install Android Platform-Tools.")
        if not self.server_path or not os.path.isfile(self.server_path):
            raise RuntimeError(
                "scrcpy-server not found. Install scrcpy (winget install Genymobile.scrcpy) "
                "or set DT4V_SCRCPY_SERVER."
            )

        self._stop_event.clear()
        self.last_error = ""
        self.server_logs.clear()

        # Clean stale forward if any
        _run_cmd(self._adb_cmd("forward", "--remove", f"tcp:{self.local_port}"), timeout=2.0)

        rc, out = _run_cmd(self._adb_cmd("push", self.server_path, self.DEVICE_SERVER_PATH), timeout=10.0)
        if rc != 0:
            raise RuntimeError(f"adb push scrcpy-server failed: {out}")

        socket_name = f"scrcpy_{self._scid}"
        rc, out = _run_cmd(self._adb_cmd("forward", f"tcp:{self.local_port}", f"localabstract:{socket_name}"))
        if rc != 0:
            raise RuntimeError(f"adb forward failed: {out}")

        meta_opt = "send_stream_meta=true" if self._proto_major >= 4 else "send_codec_meta=true"
        server_args = [
            f"CLASSPATH={self.DEVICE_SERVER_PATH}",
            "app_process",
            "/",
            "com.genymobile.scrcpy.Server",
            self.server_version,
            f"scid={self._scid}",
            "tunnel_forward=true",
            "audio=false",
            "video=true",
            "control=true",
            "video_codec=h264",
            f"max_size={self.max_size}",
            f"max_fps={self.max_fps}",
            f"video_bit_rate={self.bit_rate}",
            "send_device_meta=true",
            meta_opt,
            "send_frame_meta=true",
            "send_dummy_byte=true",
            "cleanup=true",
            "log_level=info",
        ]
        if self._decoder.backend == "ffmpeg":
            server_args.append("video_codec_options=repeat-previous-frame-after:long=100000")
        self._server_proc = subprocess.Popen(
            self._adb_cmd("shell", *server_args),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        self._log_thread = threading.Thread(target=self._collect_server_logs, name="dt4v-scrcpy-log", daemon=True)
        self._log_thread.start()

        # Connect video socket (retry up to 4s waiting for app_process localabstract bind)
        for _ in range(40):
            if self._stop_event.is_set():
                return
            try:
                vs = socket.create_connection(("127.0.0.1", self.local_port), timeout=1.0)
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
            self.stop()
            raise RuntimeError(f"Timed out connecting to scrcpy-server video socket. Server logs: {logs}")

        self._video_sock.settimeout(5.0)
        self._control_sock = socket.create_connection(("127.0.0.1", self.local_port), timeout=2.0)
        self._control_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        self._device_name, self._width, self._height, self._is_v5_stream = read_video_handshake(self._video_sock)
        self._decoder.set_dimensions(self._width, self._height)
        self._video_sock.settimeout(None)

        self._ctrl_drain_thread = threading.Thread(
            target=self._drain_control_socket, name="dt4v-scrcpy-ctrl-drain", daemon=True
        )
        self._ctrl_drain_thread.start()

        self._reader_thread = threading.Thread(target=self._read_loop, name="dt4v-scrcpy-video", daemon=True)
        self._reader_thread.start()

    def _reconnect_stream(self) -> bool:
        if self._reconnect_hook is not None:
            return bool(self._reconnect_hook())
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
        if not self.adb_path or not self.server_path:
            return False
        try:
            _run_cmd(self._adb_cmd("forward", "--remove", f"tcp:{self.local_port}"), timeout=2.0)
            self._launch_server_and_connect()
            return self._video_sock is not None
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False

    def _attempt_reconnect(self) -> bool:
        for attempt in range(self.max_reconnect_attempts):
            if self._stop_event.is_set():
                return False
            delay = self.reconnect_backoff_s * (2 ** attempt)
            if delay > 0 and self._stop_event.wait(delay):
                return False
            if self._reconnect_stream():
                self.reconnect_count += 1
                return True
        return False

    def _read_loop(self) -> None:
        assert self._video_sock is not None
        while not self._stop_event.is_set():
            try:
                if self._video_sock is None:
                    raise RuntimeError("video socket is closed")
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
                bgr = self.decode_h264_packet(payload, is_config=is_config)
                if bgr is not None:
                    self.ring_buffer.push(bgr)
            except Exception as exc:
                if not self._stop_event.is_set():
                    self.last_error = f"{type(exc).__name__}: {exc}"
                    if self.auto_reconnect and self._attempt_reconnect():
                        continue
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
        if self.adb_path:
            _run_cmd(self._adb_cmd("forward", "--remove", f"tcp:{self.local_port}"), timeout=2.0)
