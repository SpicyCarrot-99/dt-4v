import os
import re
import struct
from typing import Optional, Tuple

import numpy as np

from src.arbitrator import TrackArbitrator
from src.common.coords import NormBox, NormPoint
from src.common.types import ForegroundApp, FramePacket, TrackMode
from src.l0_bus.interfaces import TouchBus, VideoSource
from src.l0_bus.ring_buffer import LatestFrameRingBuffer
from src.l0_bus.touch_injector import (
    ACTION_DOWN,
    MSG_TYPE_INJECT_TEXT,
    MSG_TYPE_INJECT_TOUCH_EVENT,
    MSG_TYPE_SET_CLIPBOARD,
    ScrcpyTouchInjector,
    pack_touch_event,
)
from src.track_a.realtime_loop import OpenCVTemplateDetector, RealtimePixelLoop


def test_scrcpy_32byte_touch_packet_and_humanize() -> None:
    pkt = pack_touch_event(ACTION_DOWN, 540, 1200, 1080, 2400)
    assert len(pkt) == 32
    msg_type, action, ptr_id, x, y, w, h, pressure, act_btn, btns = struct.unpack(">BBqiiHHHII", pkt)
    assert msg_type == MSG_TYPE_INJECT_TOUCH_EVENT
    assert action == ACTION_DOWN
    assert (x, y, w, h) == (540, 1200, 1080, 2400)
    assert pressure == 0xFFFF

    sent_packets = []
    waits = []

    class _FakeSock:
        def sendall(self, data: bytes) -> None:
            sent_packets.append(data)

    inj = ScrcpyTouchInjector(
        lambda: _FakeSock(),  # type: ignore[arg-type]
        lambda: (1080, 2400),
        wait_fn=lambda s: waits.append(s),
    )
    inj.tap(NormPoint(0.5, 0.5), humanize=True)
    assert len(sent_packets) == 2
    assert len(waits) == 1
    assert 0.030 <= waits[0] <= 0.060
    _, _, _, hx, hy, _, _, _, _, _ = struct.unpack(">BBqiiHHHII", sent_packets[0])
    base_x, base_y = NormPoint(0.5, 0.5).to_pixel(1080, 2400)
    assert abs(hx - base_x) <= 3
    assert abs(hy - base_y) <= 3

    sent_packets.clear()
    inj.inject_text("hello")
    assert sent_packets[0][0] == MSG_TYPE_INJECT_TEXT
    inj.inject_text("打开显示")
    assert sent_packets[1][0] == MSG_TYPE_SET_CLIPBOARD
    assert "打开显示".encode("utf-8") in sent_packets[1]


def test_arbitrator_zero_model_switch() -> None:
    arb = TrackArbitrator()
    assert arb.decide(ForegroundApp("com.miHoYo.GenshinImpact")) == TrackMode.TRACK_A
    assert arb.decide(ForegroundApp("com.android.settings")) == TrackMode.TRACK_B


def test_track_a_p95_under_45ms_and_cooldown() -> None:
    frame = np.random.randint(0, 255, (1200, 600, 3), dtype=np.uint8)
    tmpl = frame[500:540, 280:320].copy()
    rb = LatestFrameRingBuffer()
    rb.push(frame)

    class _V(VideoSource):
        def start(self) -> None: pass
        def stop(self) -> None: pass
        def get_latest_frame(self) -> Optional[FramePacket]: return rb.get_latest()
        def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]: return rb.get_latest()
        def get_resolution(self) -> Tuple[int, int]: return (600, 1200)

    taps = []

    class _T(TouchBus):
        def tap(self, pt: NormPoint, humanize: bool = False) -> None: taps.append(pt)
        def swipe(self, start: NormPoint, end: NormPoint, duration_ms: int = 250, steps: int = 10, humanize: bool = False) -> None: pass
        def press_back(self) -> None: pass
        def inject_text(self, text: str) -> None: pass

    loop = RealtimePixelLoop(_V(), _T(), OpenCVTemplateDetector(tmpl), roi=NormBox(0.2, 0.2, 0.8, 0.8), cooldown_s=10.0)
    stats = loop.run(max_cycles=30)
    assert stats["p95_ms"] <= 45.0
    assert len(taps) == 1  # Cooldown prevents double-tap


def test_hard_redlines_static_scan() -> None:
    forbidden = [
        r"exec-out\s+screencap",
        r"adb\s+shell\s+input",
        r"uiautomator\s+dump",
        r"time\.sleep\(",
    ]
    for folder in ("src", "tools"):
        for root, _, files in os.walk(folder):
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(root, fn)
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
                for pat in forbidden:
                    assert re.search(pat, text) is None, f"Forbidden pattern '{pat}' found in {path}"
