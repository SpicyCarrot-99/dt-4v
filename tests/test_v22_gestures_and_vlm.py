"""v2.2: long_press / press_key wire format, VLM new actions, zoom refinement, Track A long_press."""
from __future__ import annotations

import struct
from typing import List, Optional, Tuple

import numpy as np
import pytest

from src.common.coords import NormPoint
from src.common.types import ActionSpec, ActionType, FramePacket
from src.l0_bus import interfaces
from src.l0_bus.interfaces import TouchBus, VideoSource
from src.l0_bus.touch_injector import (
    ACTION_DOWN,
    ACTION_UP,
    MSG_TYPE_INJECT_KEYCODE,
    MSG_TYPE_INJECT_TOUCH_EVENT,
    ScrcpyTouchInjector,
)
from src.track_a.policy import load_track_a_policy
from src.track_a.realtime_loop import RealtimePixelLoop
from src.track_b.vlm_escalator import (
    SYSTEM_PROMPT_NO_COT,
    MockVLMBackend,
    VLMEscalator,
    parse_vlm_action_details,
)


class _FakeSock:
    def __init__(self) -> None:
        self.sent: List[bytes] = []

    def sendall(self, data: bytes) -> None:
        self.sent.append(bytes(data))


def _injector(waits: Optional[list] = None):
    sock = _FakeSock()
    waits = waits if waits is not None else []
    inj = ScrcpyTouchInjector(lambda: sock, lambda: (1080, 2400), wait_fn=waits.append)
    return inj, sock, waits


def test_keycode_constants() -> None:
    assert (interfaces.KEYCODE_HOME, interfaces.KEYCODE_ENTER) == (3, 66)
    assert (interfaces.KEYCODE_DEL, interfaces.KEYCODE_APP_SWITCH) == (67, 187)


def test_long_press_wire_format_and_hold() -> None:
    inj, sock, waits = _injector()
    inj.long_press(NormPoint(0.5, 0.5), duration_ms=800)
    assert len(sock.sent) == 2
    assert all(len(p) == 32 and p[0] == MSG_TYPE_INJECT_TOUCH_EVENT for p in sock.sent)
    assert sock.sent[0][1] == ACTION_DOWN and sock.sent[1][1] == ACTION_UP
    # pressure field: DOWN=0xFFFF, UP=0 (">BBqiiHHHII" -> offset 22)
    assert struct.unpack_from(">H", sock.sent[0], 22)[0] == 0xFFFF
    assert struct.unpack_from(">H", sock.sent[1], 22)[0] == 0
    assert waits == [pytest.approx(0.8)]


def test_long_press_duration_clamped_and_humanize_jitter() -> None:
    inj, _sock, waits = _injector()
    inj.long_press(NormPoint(0.1, 0.1), duration_ms=5)
    inj.long_press(NormPoint(0.1, 0.1), duration_ms=999999)
    assert waits == [pytest.approx(0.1), pytest.approx(10.0)]
    inj2, _s2, waits2 = _injector()
    inj2.long_press(NormPoint(0.5, 0.5), duration_ms=600, humanize=True)
    assert 0.575 <= waits2[0] <= 0.625


def test_press_key_home_enter_and_negative() -> None:
    inj, sock, _ = _injector()
    inj.press_home()
    inj.press_enter()
    inj.press_key(187)
    assert len(sock.sent) == 6
    for p in sock.sent:
        assert len(p) == 14 and p[0] == MSG_TYPE_INJECT_KEYCODE
    codes = [struct.unpack_from(">I", p, 2)[0] for p in sock.sent]
    assert codes == [3, 3, 66, 66, 187, 187]
    assert [p[1] for p in sock.sent] == [ACTION_DOWN, ACTION_UP] * 3
    with pytest.raises(ValueError):
        inj.press_key(-1)


def test_touchbus_defaults_do_not_break_legacy_subclass() -> None:
    calls: List[str] = []

    class _Legacy(TouchBus):
        def tap(self, pt, humanize=False): calls.append("tap")
        def swipe(self, start, end, duration_ms=250, steps=10, humanize=False): pass
        def press_back(self): pass
        def inject_text(self, text): pass

    bus = _Legacy()
    bus.long_press(NormPoint(0.5, 0.5))
    bus.press_key(3)
    bus.press_home()
    bus.press_enter()
    assert calls == ["tap"]


def test_vlm_parse_all_actions_and_omitted_xy() -> None:
    for name, at in [
        ("home", ActionType.HOME),
        ("enter", ActionType.ENTER),
        ("back", ActionType.BACK),
        ("done", ActionType.DONE),
        ("wait", ActionType.WAIT),
        ("keyevent", ActionType.KEYEVENT),
    ]:
        d = parse_vlm_action_details('{"action":"%s","conf":0.9}' % name)
        assert d["action"] == at
        assert (d["point"].x, d["point"].y) == (0.5, 0.5)
    for a in ("long_press", "home", "enter", "wait"):
        assert a in SYSTEM_PROMPT_NO_COT
    assert "duration_ms" in SYSTEM_PROMPT_NO_COT


def test_vlm_parse_duration_and_keycode_defaults_and_clamps() -> None:
    assert parse_vlm_action_details('{"action":"long_press","xy":[100,100]}')["duration_ms"] == 600
    assert parse_vlm_action_details('{"action":"wait"}')["duration_ms"] == 1000
    assert parse_vlm_action_details('{"action":"swipe","xy":[1,1],"xy2":[2,2]}')["duration_ms"] == 250
    assert parse_vlm_action_details('{"action":"tap","xy":[1,1]}')["duration_ms"] == 0
    assert parse_vlm_action_details('{"action":"wait","duration_ms":99999}')["duration_ms"] == 10000
    assert parse_vlm_action_details('{"action":"wait","duration_ms":-5}')["duration_ms"] == 0
    d = parse_vlm_action_details('{"action":"keyevent","keycode":-7}')
    assert d["keycode"] == 0
    assert parse_vlm_action_details('{"action":"keyevent","keycode":66}')["keycode"] == 66


def test_vlm_ground_long_press_zoom_refinement_and_propagation() -> None:
    seq = []

    def handler(prompt: str, img: np.ndarray, zoom: bool) -> str:
        seq.append(zoom)
        if not zoom:
            return '{"action":"long_press","xy":[500,500],"conf":0.5,"duration_ms":900}'
        return '{"action":"long_press","xy":[500,500],"conf":0.95}'

    vlm = VLMEscalator(l15_backend=MockVLMBackend(handler=handler), l2_backend=MockVLMBackend())
    frame = np.zeros((400, 200, 3), dtype=np.uint8)
    spec = vlm.ground("hold", frame, tier="l15")
    assert seq == [False, True]
    assert spec.action == ActionType.LONG_PRESS
    assert spec.meta["zoom_refined"] is True
    assert spec.duration_ms == 900
    assert spec.conf >= 0.95


def test_vlm_ground_zoom_override_preserves_non_coord_action() -> None:
    def handler(prompt: str, img: np.ndarray, zoom: bool) -> str:
        if not zoom:
            return '{"action":"tap","xy":[500,500],"conf":0.4}'
        return '{"action":"keyevent","keycode":187,"conf":0.9}'

    vlm = VLMEscalator(l15_backend=MockVLMBackend(handler=handler), l2_backend=MockVLMBackend())
    spec = vlm.ground("x", np.zeros((400, 200, 3), dtype=np.uint8), tier="l15")
    assert spec.action == ActionType.KEYEVENT
    assert spec.keycode == 187


def test_actionspec_new_defaults() -> None:
    spec = ActionSpec(action=ActionType.LONG_PRESS)
    assert spec.duration_ms == 0 and spec.keycode == 0
    assert {ActionType.HOME.value, ActionType.ENTER.value, ActionType.KEYEVENT.value, ActionType.WAIT.value} == {
        "home", "enter", "keyevent", "wait",
    }


def test_track_a_policy_long_press_default_and_execution(tmp_path) -> None:
    y = tmp_path / "p.yaml"
    y.write_text(
        """
rules:
  - id: hold_red
    priority: 10
    roi: [0.0, 0.0, 1.0, 1.0]
    match:
      type: color_hsv
      hsv_lower: [0, 100, 100]
      hsv_upper: [10, 255, 255]
      min_ratio: 0.1
    action: long_press
  - id: hold_red_custom
    priority: 5
    roi: [0.0, 0.0, 1.0, 1.0]
    match:
      type: color_hsv
      hsv_lower: [0, 100, 100]
      hsv_upper: [10, 255, 255]
    action: long_press
    duration_ms: 20
""",
        encoding="utf-8",
    )
    pol = load_track_a_policy(str(y))
    durs = {r.id: r.duration_ms for r in pol.rules}
    assert durs["hold_red"] == 600
    assert durs["hold_red_custom"] == 50  # clamped >= 50

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "rules:\n  - id: b\n    roi: [0,0,1,1]\n    match:\n      type: color_hsv\n"
        "      hsv_lower: [0,0,0]\n      hsv_upper: [179,255,255]\n    action: double_tap\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_track_a_policy(str(bad))

    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[:, :] = (0, 0, 230)  # pure red

    class _V(VideoSource):
        def start(self) -> None: pass
        def stop(self) -> None: pass
        def get_latest_frame(self) -> Optional[FramePacket]: return FramePacket(frame=frame, timestamp=0.0, seq=1)
        def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]: return self.get_latest_frame()
        def get_resolution(self) -> Tuple[int, int]: return (200, 200)

    got: List[Tuple[float, float, int]] = []

    class _T(TouchBus):
        def tap(self, pt, humanize=False): got.append(("tap", 0, 0))
        def swipe(self, start, end, duration_ms=250, steps=10, humanize=False): pass
        def press_back(self): pass
        def inject_text(self, text): pass
        def long_press(self, pt, duration_ms=600, humanize=False):
            got.append((pt.x, pt.y, duration_ms))

    loop = RealtimePixelLoop(_V(), _T(), policy=pol, cooldown_s=0.0, target_hz=30.0)
    loop.step_once(frame)
    assert got and got[0][2] == 600
