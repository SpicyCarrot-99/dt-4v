"""UTG consecutive-failure demotion, P_route runner hooks, and crop_roi HSV detection/export tests."""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.coords import NormPoint
from src.shell.controller import ShellController
from src.track_a.policy import load_track_a_policy
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.runner import TrackBRunner
from src.track_b.vlm_escalator import MockVLMBackend, VLMEscalator
from tests.test_utg_and_runner import _MockProto, _StatefulMockTouch, _StatefulMockVideo
from tools.crop_roi import extract_hsv_ranges_from_crop, main as crop_main


def _fail_count(utg: SQLiteUTG, sid: int, key: str) -> int:
    row = utg.conn.execute(
        "SELECT fail_count FROM edges WHERE src_state_id=? AND intent_key=?", (sid, key)
    ).fetchone()
    return int(row["fail_count"])


def test_utg_three_failures_demote_and_success_upsert_restore() -> None:
    with tempfile.TemporaryDirectory() as td:
        utg = SQLiteUTG(os.path.join(td, "utg.db"))
        try:
            sid = utg.upsert_state("com.a.b", ".Main", 0x1234)
            for _ in range(50):
                utg.upsert_edge(sid, "go", "tap", NormPoint(0.5, 0.5))
            edge = utg.lookup_edge(sid, "go")
            assert edge is not None and edge.hit_count == 50

            utg.record_edge_failure(sid, "go")
            utg.record_edge_failure(sid, "go")
            assert utg.lookup_edge(sid, "go") is not None
            utg.record_edge_failure(sid, "go")
            assert utg.lookup_edge(sid, "go") is None  # demoted despite hit_count=50
            demoted = utg.lookup_edge(sid, "go", skip_demoted=False)
            assert demoted is not None and demoted.fail_count == 3
            assert demoted.confidence < 1.0 and demoted.confidence >= 0.1

            # upsert restores
            utg.upsert_edge(sid, "go", "tap", NormPoint(0.4, 0.4))
            restored = utg.lookup_edge(sid, "go")
            assert restored is not None and restored.fail_count == 0

            # success resets consecutive failures
            utg.record_edge_failure(sid, "go")
            utg.record_edge_failure(sid, "go")
            utg.record_edge_success(sid, "go")
            assert _fail_count(utg, sid, "go") == 0
            assert utg.lookup_edge(sid, "go") is not None
        finally:
            utg.close()


class _RecShell(ShellController):
    def __init__(self, conn: sqlite3.Connection, skip: bool) -> None:
        super().__init__(conn=conn)
        self.skip = skip
        self.recorded = []
        self.skip_calls = 0

    def should_skip_l15(self, ctx) -> bool:  # type: ignore[override]
        self.skip_calls += 1
        return self.skip

    def record_tier_outcome(self, tier, success, ctx) -> float:  # type: ignore[override]
        self.recorded.append((tier, bool(success)))
        return 0.0


def _build_runner(utg: SQLiteUTG, skip: bool, l15_conf: float):
    counts = {"l15": 0, "l2": 0}

    def l15_h(prompt, img, zoom):
        counts["l15"] += 1
        return '{"action":"tap","xy":[500,200],"conf":%s}' % l15_conf

    def l2_h(prompt, img, zoom):
        counts["l2"] += 1
        return '{"action":"tap","xy":[500,200],"conf":0.95}'

    vlm = VLMEscalator(
        l15_backend=MockVLMBackend(handler=l15_h),
        l2_backend=MockVLMBackend(handler=l2_h),
    )
    video = _StatefulMockVideo()
    touch = _StatefulMockTouch(video)
    shell = _RecShell(utg.conn, skip)
    runner = TrackBRunner(video, touch, _MockProto(), utg, vlm=vlm, humanize=False, shell=shell)
    runner.settle.settle_s = 0.0
    return runner, shell, counts


def test_runner_p_route_skip_goes_straight_to_l2() -> None:
    with tempfile.TemporaryDirectory() as td:
        utg = SQLiteUTG(os.path.join(td, "utg.db"))
        try:
            runner, shell, counts = _build_runner(utg, skip=True, l15_conf=0.9)
            res = runner.run_step("open_wifi", "Tap Wi-Fi")
            assert res.success and res.layer_used == "l2"
            assert counts["l15"] == 0 and counts["l2"] == 1
            assert shell.skip_calls >= 1
            assert ("l2", True) in shell.recorded
        finally:
            utg.close()


def test_runner_l15_fallback_to_l2_is_learned() -> None:
    with tempfile.TemporaryDirectory() as td:
        utg = SQLiteUTG(os.path.join(td, "utg.db"))
        try:
            runner, shell, counts = _build_runner(utg, skip=False, l15_conf=0.4)
            res = runner.run_step("open_wifi", "Tap Wi-Fi")
            assert res.success and res.layer_used == "l2"
            assert counts["l15"] >= 1 and counts["l2"] >= 1
            assert shell.recorded[0] == ("l15", False)
            assert ("l2", True) in shell.recorded
        finally:
            utg.close()


def test_runner_utg_failure_records_demotion() -> None:
    with tempfile.TemporaryDirectory() as td:
        utg = SQLiteUTG(os.path.join(td, "utg.db"))
        try:
            runner, _shell, _counts = _build_runner(utg, skip=False, l15_conf=0.9)
            assert runner.run_step("open_wifi", "Tap Wi-Fi").success
            # State 0 again; UTG edge is hit and succeeds -> fail_count stays 0, hit_count grows
            runner.video.push_state(0)
            res = runner.run_step("open_wifi", "Tap Wi-Fi")
            assert res.layer_used == "l1_utg"
            assert res.action_spec.meta.get("utg_state_id") is not None
            sid = int(res.action_spec.meta["utg_state_id"])
            assert _fail_count(utg, sid, "open_wifi") == 0
        finally:
            utg.close()


def _solid_bgr(h: int, s: int, v: int, shape=(40, 40)) -> np.ndarray:
    hsv = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
    hsv[:, :] = (h, s, v)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def test_extract_hsv_red_wrap_splits_two_ranges() -> None:
    img = _solid_bgr(3, 220, 220)
    img[:, 20:] = _solid_bgr(176, 220, 220)[:, 20:]
    info = extract_hsv_ranges_from_crop(img)
    assert info["recommended_match_type"] == "color_hsv"
    assert len(info["hsv_ranges"]) == 2
    (lo1, hi1), (lo2, hi2) = info["hsv_ranges"]
    assert lo1[0] == 0 and hi1[0] < 20
    assert hi2[0] == 179 and lo2[0] > 160


def test_extract_hsv_green_single_range_and_gray_template() -> None:
    green = extract_hsv_ranges_from_crop(_solid_bgr(60, 200, 200))
    assert green["recommended_match_type"] == "color_hsv"
    assert len(green["hsv_ranges"]) == 1
    lo, hi = green["hsv_ranges"][0]
    assert lo[0] <= 60 <= hi[0]

    gray = extract_hsv_ranges_from_crop(np.full((40, 40, 3), 128, dtype=np.uint8))
    assert gray["recommended_match_type"] == "template"
    assert gray["hsv_ranges"][0][0][0] == 0 and gray["hsv_ranges"][0][1][0] == 179


def test_crop_roi_cli_exports_valid_policy_yaml() -> None:
    with tempfile.TemporaryDirectory() as td:
        img_path = os.path.join(td, "shot.png")
        screen = np.full((200, 100, 3), 240, dtype=np.uint8)
        screen[40:120, 10:90] = _solid_bgr(60, 220, 220, (80, 80))
        cv2.imwrite(img_path, screen)
        out_png = os.path.join(td, "crop.png")
        out_yaml = os.path.join(td, "pol", "policy.yaml")
        rc = crop_main([
            "--image", img_path, "--out", out_png,
            "--box", "0.1", "0.2", "0.9", "0.6",
            "--detect-hsv", "--export-policy", out_yaml,
        ])
        assert rc == 0
        with open(out_yaml, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        assert data["rules"][0]["match"]["type"] == "color_hsv"
        policy = load_track_a_policy(out_yaml)
        assert len(policy.rules) == 1
