import json
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pytest

from src import cli
from src.common.coords import NormBox, NormPoint
from src.common.types import ForegroundApp, FramePacket, TrackMode
from src.engine import DT4VEngine
from src.l0_bus.interfaces import ProtocolBus, TouchBus, VideoSource
from src.l0_bus.ring_buffer import LatestFrameRingBuffer
from src.track_a.policy import (
    PixelCondition,
    SubCondition,
    TrackAPolicy,
    TrackARule,
    load_track_a_policy,
)
from src.track_a.realtime_loop import OpenCVTemplateDetector, RealtimePixelLoop
from src.track_b.l1_utg import SQLiteUTG


def _hsv_cond(low: Tuple[int, int, int], high: Tuple[int, int, int], min_ratio: float = 0.2) -> PixelCondition:
    return PixelCondition(kind="color_hsv", hsv_ranges=[(low, high)], min_ratio=min_ratio)


def test_policy_priority_edge_trigger_unlock_and_debounce() -> None:
    # Green block at top-right (high priority, edge_trigger), blue block at bottom-left (low priority, edge_trigger)
    def make_frame(green: bool, blue: bool) -> np.ndarray:
        img = np.zeros((400, 400, 3), dtype=np.uint8)
        if green:
            img[20:100, 280:380] = (0, 220, 0)  # BGR green -> H~60
        if blue:
            img[280:380, 20:120] = (220, 0, 0)  # BGR blue -> H~120
        return img

    r_high = TrackARule(
        id="high_green",
        priority=100,
        roi=NormBox(0.6, 0.0, 1.0, 0.35),
        match=_hsv_cond((45, 100, 100), (75, 255, 255)),
        action="tap",
        cooldown_s=0.0,
        edge_trigger=True,
    )
    r_low = TrackARule(
        id="low_blue",
        priority=10,
        roi=NormBox(0.0, 0.6, 0.4, 1.0),
        match=_hsv_cond((105, 100, 100), (135, 255, 255)),
        action="tap",
        cooldown_s=0.0,
        stable_frames=2,
        edge_trigger=True,
    )
    policy = TrackAPolicy([r_low, r_high])

    # Frame 1 (now=0.0): both present -> high_green fires once and locks
    d1 = policy.evaluate(make_frame(True, True), now=0.0)
    assert d1 is not None and d1.rule_id == "high_green"

    # Frame 2..3: high_green stays locked; low_blue needs 2 stable frames -> fires on frame 3 and locks
    d2 = policy.evaluate(make_frame(True, True), now=0.1)
    assert d2 is None
    d3 = policy.evaluate(make_frame(True, True), now=0.2)
    assert d3 is not None and d3.rule_id == "low_blue"

    # Frame 4: high_green disappears (so it unlocks), low_blue stays locked -> None
    assert policy.evaluate(make_frame(False, True), now=0.3) is None

    # Frame 5: high_green reappears AND low_blue disappears!
    # High-priority wins Frame 5, but low_blue MUST still unlock on disappearance!
    d5 = policy.evaluate(make_frame(True, False), now=0.4)
    assert d5 is not None and d5.rule_id == "high_green"
    assert r_low.edge_locked is False

    # Frame 6..7: high_green locked, low_blue reappears for 2 frames -> fires again (no deadlock!)
    assert policy.evaluate(make_frame(True, True), now=0.5) is None
    d7 = policy.evaluate(make_frame(True, True), now=0.6)
    assert d7 is not None and d7.rule_id == "low_blue"


def test_policy_require_present_absent_no_premature_lock_or_debounce() -> None:
    def make_frame(main_on: bool, gate_on: bool, blocker_on: bool) -> np.ndarray:
        img = np.zeros((300, 300, 3), dtype=np.uint8)
        if main_on:
            img[10:90, 10:90] = (0, 220, 0)
        if gate_on:
            img[10:90, 210:290] = (220, 0, 0)
        if blocker_on:
            img[210:290, 10:90] = (0, 0, 220)  # Red BGR
        return img

    rule = TrackARule(
        id="gated",
        priority=50,
        roi=NormBox(0.0, 0.0, 0.35, 0.35),
        match=_hsv_cond((45, 100, 100), (75, 255, 255)),
        require_present=SubCondition(
            roi=NormBox(0.65, 0.0, 1.0, 0.35),
            condition=_hsv_cond((105, 100, 100), (135, 255, 255)),
        ),
        require_absent=SubCondition(
            roi=NormBox(0.0, 0.65, 0.35, 1.0),
            condition=_hsv_cond((0, 100, 100), (15, 255, 255)),
        ),
        stable_frames=2,
        edge_trigger=True,
        cooldown_s=0.0,
    )
    policy = TrackAPolicy([rule])

    # Main present, but gate missing -> must NOT pre-accumulate stable_count or lock edge_trigger
    assert policy.evaluate(make_frame(True, False, False), now=1.0) is None
    assert rule.stable_count == 0
    assert rule.edge_locked is False

    # Gate appears, blocker present -> blocked
    assert policy.evaluate(make_frame(True, True, True), now=1.1) is None
    assert rule.stable_count == 0

    # Blocker gone: requires full 2 stable frames from 0
    assert policy.evaluate(make_frame(True, True, False), now=1.2) is None
    assert rule.stable_count == 1
    hit = policy.evaluate(make_frame(True, True, False), now=1.3)
    assert hit is not None and hit.rule_id == "gated"


def test_policy_yaml_red_hsv_wrap_swipe_stop_and_validation(tmp_path) -> None:
    tmpl_path = tmp_path / "btn.png"
    tmpl = np.full((24, 24, 3), 200, dtype=np.uint8)
    cv2.imwrite(str(tmpl_path), tmpl)

    yaml_path = tmp_path / "policy.yaml"
    yaml_path.write_text(
        """
name: test_pol
rules:
  - id: swipe_tmpl
    priority: 50
    roi: [0.0, 0.0, 0.5, 0.5]
    match:
      type: template
      template: btn.png
      threshold: 0.9
    action: swipe
    end_point: [0.8, 0.8]
    duration_ms: 120
    max_triggers: 1
  - id: stop_red
    priority: 10
    roi: [0.5, 0.5, 1.0, 1.0]
    match:
      type: color_hsv
      hsv_ranges:
        - [[0, 120, 120], [10, 255, 255]]
        - [[170, 120, 120], [179, 255, 255]]
      min_ratio: 0.25
    action: stop
""",
        encoding="utf-8",
    )

    pol = load_track_a_policy(str(yaml_path))
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[20:44, 20:44] = 200
    frame[120:180, 120:180] = (0, 0, 230)  # Pure red (H=0)

    class _V(VideoSource):
        def start(self) -> None: pass
        def stop(self) -> None: pass
        def get_latest_frame(self) -> Optional[FramePacket]: return FramePacket(frame=frame, timestamp=0.0, seq=1)
        def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]: return self.get_latest_frame()
        def get_resolution(self) -> Tuple[int, int]: return (200, 200)

    actions: List[str] = []

    class _T(TouchBus):
        def tap(self, pt: NormPoint, humanize: bool = False) -> None: actions.append("tap")
        def swipe(self, start: NormPoint, end: NormPoint, duration_ms: int = 250, steps: int = 10, humanize: bool = False) -> None:
            actions.append(f"swipe:{duration_ms}")
        def press_back(self) -> None: actions.append("back")
        def inject_text(self, text: str) -> None: pass

    loop = RealtimePixelLoop(_V(), _T(), policy=pol, cooldown_s=0.0, target_hz=30.0)
    stats = loop.run(max_cycles=10)
    assert actions == ["swipe:120"]
    assert loop.stop_reason == "policy:stop_red"
    assert stats["count"] == 2.0  # Cycle 1 swiped (max_triggers=1), Cycle 2 stopped immediately
    assert stats["p95_ms"] <= 45.0

    # Bad HSV / pixel-coord ROI must raise ValueError
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        "rules:\n  - id: bad\n    roi: [0, 0, 1080, 2400]\n    match:\n      type: color_hsv\n      hsv_lower: [0, 0, 0]\n      hsv_upper: [179, 255, 255]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="roi"):
        load_track_a_policy(str(bad_yaml))


def test_engine_resets_policy_on_track_switch_and_cli_mock(tmp_path, capsys) -> None:
    pol = TrackAPolicy([
        TrackARule(
            id="once",
            priority=10,
            roi=NormBox(0.0, 0.0, 1.0, 1.0),
            match=_hsv_cond((95, 80, 100), (130, 255, 255), min_ratio=0.01),
            action="tap",
            max_triggers=1,
            stop_after_trigger=True,
        )
    ])
    pol.rules[0].trigger_count = 1  # Dirty pre-switch state

    rb = LatestFrameRingBuffer()
    img = np.full((240, 160, 3), 240, dtype=np.uint8)
    img[60:120, 40:120] = (230, 120, 40)  # Blue BGR
    rb.push(img)

    class _V(VideoSource):
        def start(self) -> None: pass
        def stop(self) -> None: pass
        def get_latest_frame(self) -> Optional[FramePacket]: return rb.get_latest()
        def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]: return rb.get_latest()
        def get_resolution(self) -> Tuple[int, int]: return (160, 240)

    taps: List[NormPoint] = []

    class _T(TouchBus):
        def tap(self, pt: NormPoint, humanize: bool = False) -> None: taps.append(pt)
        def swipe(self, start: NormPoint, end: NormPoint, duration_ms: int = 250, steps: int = 10, humanize: bool = False) -> None: pass
        def press_back(self) -> None: pass
        def inject_text(self, text: str) -> None: pass

    class _P(ProtocolBus):
        def launch_intent(self, uri_or_component: str) -> bool: return True
        def get_foreground_app(self) -> ForegroundApp: return ForegroundApp("com.miHoYo.test")

    utg = SQLiteUTG(str(tmp_path / "utg.db"))
    try:
        eng = DT4VEngine(_V(), _T(), _P(), utg=utg, humanize=False)
        res = eng.run_auto(max_cycles=5, track_a_policy=pol)
        assert len(taps) == 1
        assert res["cycles"] == 1
        assert res["stop_reason"] == "policy:once"
    finally:
        utg.close()

    # Example policy file loads cleanly
    ex_pol = load_track_a_policy("flows/track_a_policy.example.yaml")
    assert len(ex_pol.rules) == 3

    # CLI mock checks for both `track-a --policy` and `auto --policy`
    cli_pol = tmp_path / "cli_policy.yaml"
    cli_pol.write_text(
        """
name: cli_mock_policy
rules:
  - id: tap_mock_bar
    priority: 10
    roi: [0.05, 0.05, 0.95, 0.50]
    match:
      type: color_hsv
      hsv_lower: [5, 100, 100]
      hsv_upper: [30, 255, 255]
      min_ratio: 0.01
    action: tap
""",
        encoding="utf-8",
    )
    assert cli.main(["track-a", "--policy", str(cli_pol), "--cycles", "3", "--mock"]) == 0
    out_ta = json.loads(capsys.readouterr().out)
    assert out_ta["hits"] >= 1

    assert cli.main(["auto", "--policy", str(cli_pol), "--cycles", "3", "--db", str(tmp_path / "cli.db"), "--mock"]) == 0
    out_auto = json.loads(capsys.readouterr().out)
    assert "track_a" in out_auto["modes"]
    assert out_auto["track_a_stats"]["hits"] >= 1
