import os
import tempfile
from typing import Optional, Tuple

import cv2
import numpy as np

from src.common.coords import NormPoint
from src.common.types import ForegroundApp, FramePacket
from src.l0_bus.interfaces import ProtocolBus, TouchBus, VideoSource
from src.l0_bus.ring_buffer import LatestFrameRingBuffer
from src.track_b.l1_utg import LocalROIAnchorMatcher, SQLiteUTG, load_flow_yaml
from src.common.coords import NormBox
from src.track_b.runner import TrackBRunner
from src.track_b.vlm_escalator import MockVLMBackend, VLMEscalator


class _StatefulMockVideo(VideoSource):
    def __init__(self) -> None:
        self.rb = LatestFrameRingBuffer()
        self.state_idx = 0
        self.push_state(0)

    def push_state(self, idx: int) -> None:
        self.state_idx = idx
        img = np.full((400, 200, 3), 240, dtype=np.uint8)
        if idx == 0:
            cv2.rectangle(img, (20, 40), (180, 120), (30, 80, 200), -1)
        else:
            cv2.circle(img, (100, 280), 50, (20, 180, 60), -1)
        self.rb.push(img)

    def start(self) -> None: pass
    def stop(self) -> None: pass
    def get_latest_frame(self) -> Optional[FramePacket]: return self.rb.get_latest()
    def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]:
        return self.rb.get_latest()
    def get_resolution(self) -> Tuple[int, int]: return (200, 400)


class _StatefulMockTouch(TouchBus):
    def __init__(self, video: _StatefulMockVideo) -> None:
        self.video = video

    def tap(self, pt: NormPoint, humanize: bool = False) -> None:
        self.video.push_state(1)

    def swipe(self, start: NormPoint, end: NormPoint, duration_ms: int = 250, steps: int = 10, humanize: bool = False) -> None:
        pass

    def press_back(self) -> None:
        pass

    def inject_text(self, text: str) -> None:
        pass


class _MockProto(ProtocolBus):
    def launch_intent(self, uri_or_component: str) -> bool:
        return True

    def get_foreground_app(self) -> ForegroundApp:
        return ForegroundApp(package="com.android.settings", activity=".Settings")


def test_l2_recovery_writes_back_to_utg_and_next_round_hits_l1() -> None:
    db_path = os.path.join(tempfile.gettempdir(), "dt4v_test_utg_writeback.db")
    if os.path.exists(db_path):
        os.remove(db_path)

    utg = SQLiteUTG(db_path)
    try:
        l15_calls = 0
        l2_calls = 0

        def l15_handler(prompt: str, img: np.ndarray, is_zoom: bool) -> str:
            nonlocal l15_calls
            l15_calls += 1
            # Low confidence on L1.5 -> forces escalation to L2
            return '{"action":"tap","xy":[500,200],"conf":0.40}'

        def l2_handler(prompt: str, img: np.ndarray, is_zoom: bool) -> str:
            nonlocal l2_calls
            l2_calls += 1
            return '{"action":"tap","xy":[500,200],"conf":0.95}'

        vlm = VLMEscalator(
            l15_backend=MockVLMBackend(handler=l15_handler),
            l2_backend=MockVLMBackend(handler=l2_handler),
        )
        video = _StatefulMockVideo()
        touch = _StatefulMockTouch(video)
        proto = _MockProto()
        runner = TrackBRunner(video, touch, proto, utg, vlm=vlm, humanize=False)
        runner.settle.settle_s = 0.0

        # Round 1: L1 miss -> L1.5 low conf -> L2 succeeds & writes back to UTG
        res1 = runner.run_step("open_wifi", "Tap Wi-Fi")
        assert res1.success is True
        assert res1.layer_used == "l2"
        assert l2_calls == 1

        # Reset screen to state 0 and run Round 2: must hit L1 directly with zero L1.5/L2 calls
        video.push_state(0)
        l15_before = l15_calls
        l2_before = l2_calls
        res2 = runner.run_step("open_wifi", "Tap Wi-Fi")
        assert res2.success is True
        assert res2.layer_used == "l1_utg"
        assert l15_calls == l15_before
        assert l2_calls == l2_before
    finally:
        utg.close()
        if os.path.exists(db_path):
            os.remove(db_path)


def test_demo_settings_yaml_loads_5_steps() -> None:
    flow = load_flow_yaml("flows/demo_settings.yaml")
    assert flow["intent"] == "android.settings.SETTINGS"
    assert len(flow["steps"]) == 5


def test_cold_start_local_roi_ocr_writes_utg_without_vlm() -> None:
    db_path = os.path.join(tempfile.gettempdir(), "dt4v_test_cold_roi.db")
    if os.path.exists(db_path):
        os.remove(db_path)

    utg = SQLiteUTG(db_path)
    try:
        vlm_calls = 0

        def fail_if_called(*args, **kwargs):
            nonlocal vlm_calls
            vlm_calls += 1
            return '{"action":"tap","xy":[500,500],"conf":0.9}'

        def fake_ocr(crop_img):
            return [([[10, 10], [80, 10], [80, 30], [10, 30]], "显示与亮度", 0.99)], 0.01

        vlm = VLMEscalator(
            l15_backend=MockVLMBackend(handler=fail_if_called),
            l2_backend=MockVLMBackend(handler=fail_if_called),
        )
        video = _StatefulMockVideo()
        touch = _StatefulMockTouch(video)
        proto = _MockProto()
        runner = TrackBRunner(
            video,
            touch,
            proto,
            utg,
            vlm=vlm,
            roi_matcher=LocalROIAnchorMatcher(ocr_engine=fake_ocr),
            humanize=False,
        )
        runner.settle.settle_s = 0.0
        res = runner.run_step(
            "open_display",
            "Tap Display",
            anchor_roi=NormBox(0.05, 0.2, 0.95, 0.8),
            anchor_texts=["显示与亮度", "Display"],
        )
        assert res.success is True
        assert res.layer_used == "l1_roi_anchor"
        assert vlm_calls == 0

        # Next round must hit L1 UTG directly
        video.push_state(0)
        res2 = runner.run_step("open_display", "Tap Display")
        assert res2.layer_used == "l1_utg"
    finally:
        utg.close()
        if os.path.exists(db_path):
            os.remove(db_path)


def test_runner_waits_for_newer_seq_and_auto_escalates_on_no_change() -> None:
    db_path = os.path.join(tempfile.gettempdir(), "dt4v_test_escalate.db")
    if os.path.exists(db_path):
        os.remove(db_path)

    utg = SQLiteUTG(db_path)
    try:
        video = _StatefulMockVideo()

        class _NoChangeThenFixTouch(TouchBus):
            def __init__(self) -> None:
                self.n = 0

            def tap(self, pt: NormPoint, humanize: bool = False) -> None:
                self.n += 1
                if self.n >= 2:
                    video.push_state(1)

            def swipe(self, *args, **kwargs) -> None: pass
            def press_back(self) -> None: pass
            def inject_text(self, text: str) -> None: pass

        runner = TrackBRunner(
            video,
            _NoChangeThenFixTouch(),
            _MockProto(),
            utg,
            humanize=False,
            post_verify_timeout_s=0.1,
        )
        runner.settle.settle_s = 0.0
        res = runner.run_step("stuck_step", "Tap target", max_recovery_attempts=1)
        assert res.success is True
        assert res.escalated is True
    finally:
        utg.close()
        if os.path.exists(db_path):
            os.remove(db_path)
