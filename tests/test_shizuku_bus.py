import socket
import struct
import threading
import av
import numpy as np

from src.l0_bus import factory
from src.l0_bus.shizuku_bus import ShizukuProtocolBridge, ShizukuScrcpyPipe
from src.l0_bus.touch_injector import ScrcpyTouchInjector
from src.common.coords import NormPoint


def test_resolve_transport_auto_pc_vs_android(monkeypatch) -> None:
    monkeypatch.setattr(factory, "is_android_host", lambda: False)
    monkeypatch.setattr(factory, "is_app_process_accessible", lambda: False)
    monkeypatch.setattr(factory, "find_rish_executable", lambda: "")
    monkeypatch.setattr(factory, "probe_shizuku_environment", lambda: {"rish_ready": True})
    assert factory.resolve_transport("auto") == "adb"

    monkeypatch.setattr(factory, "is_android_host", lambda: True)
    monkeypatch.setattr(factory, "is_app_process_accessible", lambda: True)
    monkeypatch.setattr(factory, "find_rish_executable", lambda: "/data/local/tmp/rish")
    assert factory.resolve_transport("auto") == "shizuku"

    # proot can expose both paths while Android's dynamic linker still fails.
    monkeypatch.setattr(factory, "probe_shizuku_environment", lambda: {"rish_ready": False})
    assert factory.resolve_transport("auto") == "adb"
    assert factory.resolve_transport("shizuku") == "shizuku"

    monkeypatch.setattr(factory, "is_app_process_accessible", lambda: False)
    assert factory.resolve_transport("auto") == "adb"
    assert factory.resolve_transport("adb") == "adb"


def test_shizuku_protocol_bridge_launch_and_foreground() -> None:
    cmds = []

    def fake_runner(args, timeout):
        cmds.append(args)
        if args[:2] == ["dumpsys", "window"]:
            return ""
        if args[:2] == ["dumpsys", "activity"]:
            return "topResumedActivity=ActivityRecord{91945982 u0 com.android.settings/.Settings t2}"
        return "Starting: Intent { act=android.settings.SETTINGS }"

    bridge = ShizukuProtocolBridge(rish_path="/data/local/tmp/rish", runner=fake_runner)
    assert bridge.launch_intent("android.settings.SETTINGS") is True
    assert cmds[0] == ["am", "start", "-a", "android.settings.SETTINGS"]

    fg = bridge.get_foreground_app()
    assert fg.package == "com.android.settings"
    assert fg.activity == ".Settings"


def test_shizuku_scrcpy_pipe_v5_loopback_and_touch_inject() -> None:
    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height = 160, 320
    enc.pix_fmt = "yuv420p"
    enc.options = {"preset": "ultrafast", "tune": "zerolatency"}
    img = np.full((320, 160, 3), 140, dtype=np.uint8)
    av_frm = av.VideoFrame.from_ndarray(img, format="bgr24")
    annexb = b"".join([bytes(p) for p in enc.encode(av_frm)] + [bytes(p) for p in enc.encode(None)])

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    port = srv.getsockname()[1]

    received_touch = []

    def mock_server() -> None:
        # 1. Video socket
        vs, _ = srv.accept()
        vs.sendall(b"\x00")
        vs.sendall(b"24122RKC7C".ljust(64, b"\x00"))
        vs.sendall(b"h264")
        vs.sendall(struct.pack(">III", 0x80000000, 160, 320))
        # 2. Control socket
        cs, _ = srv.accept()
        # Send one H.264 frame packet (v5: bit 62=0, bit 63=0)
        vs.sendall(struct.pack(">QI", 0, len(annexb)) + annexb)
        buf = bytearray()
        while len(buf) < 64:
            chunk = cs.recv(64 - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        received_touch.append(bytes(buf))
        cs.close()
        vs.close()

    t = threading.Thread(target=mock_server, daemon=True)
    t.start()

    pipe = ShizukuScrcpyPipe(
        rish_path="rish",
        server_path="scrcpy-server",
        socket_connector=lambda _name, to: socket.create_connection(("127.0.0.1", port), timeout=to),
    )
    pipe._connect_sockets("scrcpy_test")
    pkt = pipe.wait_for_frame(after_seq=0, timeout=2.0)
    assert pkt is not None
    assert pkt.source == "shizuku"
    assert pkt.frame.shape == (320, 160, 3)

    injector = ScrcpyTouchInjector(lambda: pipe.control_socket, pipe.get_resolution, wait_fn=lambda _: None)
    injector.tap(NormPoint(0.5, 0.5), humanize=False)
    t.join(timeout=2.0)
    pipe.stop()
    srv.close()

    assert len(received_touch) == 1
    assert len(received_touch[0]) == 64  # DOWN (32B) + UP (32B)


def test_create_l0_bus_factory_adb_and_shizuku() -> None:
    v1, t1, p1, m1 = factory.create_l0_bus(transport="adb")
    assert m1 == "adb"
    v2, t2, p2, m2 = factory.create_l0_bus(transport="shizuku")
    assert m2 == "shizuku"
    assert isinstance(v2, ShizukuScrcpyPipe)
    assert isinstance(p2, ShizukuProtocolBridge)
    assert isinstance(t2, ScrcpyTouchInjector)


def test_shizuku_pipe_autodetects_proto_major_and_streams_jar(monkeypatch, tmp_path) -> None:
    fake_jar = tmp_path / "scrcpy-win64-v5.0.1" / "scrcpy-server"
    fake_jar.parent.mkdir(parents=True)
    fake_jar.write_bytes(b"JAR_BYTES")

    pipe = ShizukuScrcpyPipe(rish_path="rish", server_path=str(fake_jar))
    assert pipe.server_version == "5.0.1"
    assert pipe._proto_major == 5

    run_calls = []

    class _Done:
        returncode = 0
        stdout = b""
        stderr = b""

    monkeypatch.setattr("src.l0_bus.shizuku_bus.subprocess.run", lambda cmd, **kw: (run_calls.append((cmd, kw)), _Done())[1])
    monkeypatch.setattr("src.l0_bus.shizuku_bus.subprocess.Popen", lambda *a, **kw: None)
    monkeypatch.setattr(pipe, "_connect_sockets", lambda _name: None)

    pipe.start()
    assert any("cat > /data/local/tmp/scrcpy-server.jar" in " ".join(c[0]) and c[1].get("input") == b"JAR_BYTES" for c in run_calls)

    pipe.stop()
    assert any("pkill -f" in " ".join(c[0]) for c in run_calls)
