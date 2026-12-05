import socket
import struct
import threading
import av
import numpy as np

from src.l0_bus.protocol_bridge import AdbProtocolBridge
from src.l0_bus.scrcpy_pipe import ScrcpyVideoPipe, read_video_handshake


def test_pyav_h264_annexb_decode_pipeline() -> None:
    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height = 160, 320
    enc.pix_fmt = "yuv420p"
    enc.options = {"preset": "ultrafast", "tune": "zerolatency"}

    img = np.full((320, 160, 3), 128, dtype=np.uint8)
    av_frm = av.VideoFrame.from_ndarray(img, format="bgr24")
    pkts = [bytes(p) for p in enc.encode(av_frm)] + [bytes(p) for p in enc.encode(None)]
    annexb = b"".join(pkts)

    pipe = ScrcpyVideoPipe(adb_path="", server_path="")
    bgr = pipe.decode_h264_packet(annexb, is_config=False)
    assert bgr is not None
    assert bgr.shape == (320, 160, 3)
    assert pipe.get_resolution() == (160, 320)


def test_scrcpy_v2_and_v5_handshake_parsing() -> None:
    def _roundtrip(payload: bytes):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        cli = socket.create_connection(("127.0.0.1", srv.getsockname()[1]))
        conn, _ = srv.accept()
        t = threading.Thread(target=lambda: (conn.sendall(payload), conn.close()), daemon=True)
        t.start()
        res = read_video_handshake(cli)
        cli.close()
        srv.close()
        return res

    dev_name = b"24122RKC7C".ljust(64, b"\x00")
    v2_payload = dev_name + b"h264" + struct.pack(">II", 1080, 2400)
    name2, w2, h2, is_v5_2 = _roundtrip(v2_payload)
    assert name2 == "24122RKC7C"
    assert (w2, h2, is_v5_2) == (1080, 2400, False)

    v5_payload = dev_name + b"h264" + struct.pack(">III", 0x80000000, 324, 720)
    name5, w5, h5, is_v5_5 = _roundtrip(v5_payload)
    assert name5 == "24122RKC7C"
    assert (w5, h5, is_v5_5) == (324, 720, True)


def test_adb_protocol_bridge_android17_top_resumed_activity() -> None:
    bridge = AdbProtocolBridge(adb_path="")
    sample_act = "topResumedActivity=ActivityRecord{91945982 u0 com.android.settings/.Settings t2}"
    calls = {"n": 0}

    def fake_shell(*args, **kwargs):
        calls["n"] += 1
        return "" if calls["n"] == 1 else sample_act

    bridge._adb_shell = fake_shell  # type: ignore[method-assign]
    fg = bridge.get_foreground_app()
    assert fg.package == "com.android.settings"
    assert fg.activity == ".Settings"
