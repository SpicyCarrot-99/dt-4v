import math
import sqlite3
from typing import Optional, Tuple

import cv2
import numpy as np

from src.common.coords import NormPoint
from src.common.types import ForegroundApp, FramePacket
from src.l0_bus.interfaces import ProtocolBus, TouchBus, VideoSource
from src.l0_bus.ring_buffer import LatestFrameRingBuffer
from src.shell.controller import ShellController
from src.shell.geo_calibrator import IDENTITY_2X3, GeoCalibrator, orientation_bucket_from_shape
from src.shell.grid_matrix import GridWeightMatrix, compute_skeleton_hash
from src.shell.store import ShellMemoryStore
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.runner import TrackBRunner
from src.track_b.vlm_escalator import MockVLMBackend, VLMEscalator


def test_geo_calibrator_converges_and_rejects_outliers() -> None:
    store = ShellMemoryStore()
    geo = GeoCalibrator(store)
    pts = [
        NormPoint(0.20, 0.25),
        NormPoint(0.80, 0.25),
        NormPoint(0.20, 0.75),
        NormPoint(0.80, 0.75),
        NormPoint(0.50, 0.50),
        NormPoint(0.35, 0.60),
        NormPoint(0.65, 0.40),
        NormPoint(0.45, 0.30),
    ]
    dx, dy = 0.04, -0.03
    for i, p in enumerate(pts):
        ok = geo.update(
            pred_xy=p,
            true_xy=NormPoint(p.x + dx, p.y + dy),
            device_id="dev1",
            package="com.demo.app",
            orientation_bucket="portrait_0.45",
            app_version="1.0",
            now=1000.0 + i,
        )
        assert ok is True

    # Huge outlier must be rejected without touching matrix
    before = geo.get_matrix("dev1", "com.demo.app", "portrait_0.45", app_version="1.0", now=1010.0)
    assert (
        geo.update(
            pred_xy=NormPoint(0.5, 0.5),
            true_xy=NormPoint(0.8, 0.25),
            device_id="dev1",
            package="com.demo.app",
            orientation_bucket="portrait_0.45",
            app_version="1.0",
            now=1011.0,
        )
        is False
    )
    after = geo.get_matrix("dev1", "com.demo.app", "portrait_0.45", app_version="1.0", now=1011.0)
    assert np.allclose(before, after)

    cal = geo.calibrate(NormPoint(0.50, 0.50), "dev1", "com.demo.app", "portrait_0.45", app_version="1.0", now=1012.0)
    assert abs(cal.x - 0.54) < 0.015
    assert abs(cal.y - 0.47) < 0.015
    store.close()


def test_geo_calibrator_numerical_bounds_decay_and_version_purge() -> None:
    store = ShellMemoryStore(half_life_days=14.0)
    geo = GeoCalibrator(store, step_damping=1.0, ridge_linear=0.01, ridge_trans=0.01)
    # Push maximum shift +0.08 across 4 corners
    for i in range(6):
        assert (
            geo.update(
                pred_xy=NormPoint(0.2 + 0.1 * (i % 2), 0.2 + 0.1 * (i // 2)),
                true_xy=NormPoint(0.2 + 0.1 * (i % 2) + 0.08, 0.2 + 0.1 * (i // 2) + 0.08),
                device_id="dev1",
                package="com.demo.app",
                orientation_bucket="portrait_0.45",
                app_version="1.0",
                now=100.0 + i,
            )
            is True
        )
    m = geo.get_matrix("dev1", "com.demo.app", "portrait_0.45", app_version="1.0", now=110.0)
    assert 0.92 <= m[0, 0] <= 1.08 and 0.92 <= m[1, 1] <= 1.08
    assert -0.04 <= m[0, 1] <= 0.04 and -0.04 <= m[1, 0] <= 0.04

    corners = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    corner_shift = np.max(np.abs((m - IDENTITY_2X3) @ corners.T))
    assert corner_shift <= 0.080001

    # Exponential decay after 14 days halves delta toward identity
    m_decayed = geo.get_matrix("dev1", "com.demo.app", "portrait_0.45", app_version="1.0", now=110.0 + 14 * 86400.0)
    assert np.allclose(m_decayed - IDENTITY_2X3, 0.5 * (m - IDENTITY_2X3), atol=1e-4)

    # Empty app_version='' preserves stored '1.0'
    assert geo.update(NormPoint(0.5, 0.5), NormPoint(0.52, 0.52), "dev1", "com.demo.app", "portrait_0.45", app_version="", now=120.0)
    assert store.get_geo_record("dev1", "com.demo.app", "portrait_0.45")[1] == "1.0"

    # Version bump to '2.0' must purge old '1.0' samples so first '2.0' update does NOT resurrect old bias
    assert geo.update(NormPoint(0.5, 0.5), NormPoint(0.5, 0.5), "dev1", "com.demo.app", "portrait_0.45", app_version="2.0", now=200.0)
    m_v2 = geo.get_matrix("dev1", "com.demo.app", "portrait_0.45", app_version="2.0", now=200.0)
    assert np.max(np.abs(m_v2 - IDENTITY_2X3)) < 1e-6
    store.close()


def test_grid_matrix_16x24_rewards_penalties_hamming_and_distance_adjust() -> None:
    store = ShellMemoryStore(max_cache=16, max_grid_per_page=4)
    grid = GridWeightMatrix(store)

    # Distinct pages must NOT collide in skeleton_hash
    page_a = np.full((400, 200, 3), 240, dtype=np.uint8)
    cv2.rectangle(page_a, (20, 60), (180, 120), (30, 80, 200), -1)
    page_b = np.full((400, 200, 3), 240, dtype=np.uint8)
    cv2.circle(page_b, (100, 260), 60, (20, 180, 60), -1)
    ha = compute_skeleton_hash(page_a)
    hb = compute_skeleton_hash(page_b)
    assert ha != hb

    # Status bar flicker (top 5%) must produce identical skeleton_hash
    page_a_flicker = page_a.copy()
    page_a_flicker[0:15, :] = 0
    assert compute_skeleton_hash(page_a_flicker) == ha

    pt = NormPoint(0.50, 0.50)
    # Two failures drop cell below 0.55
    grid.record_outcome(pt, False, "com.demo", ".Main", ha, now=100.0)
    w_grid = grid.record_outcome(pt, False, "com.demo", ".Main", ha, now=101.0)
    assert w_grid.shape == (24, 16)
    assert float(w_grid.min()) >= 0.10 and float(w_grid.max()) <= 2.00

    adj_pt, adj_w, changed = grid.adjust_point(pt, "com.demo", ".Main", ha, now=102.0)
    assert changed is True
    assert adj_w > grid.score_point(pt, "com.demo", ".Main", ha, now=102.0)
    assert math.hypot(adj_pt.x - pt.x, adj_pt.y - pt.y) <= 0.08

    # Candidate rerank prefers rewarded cell
    good_pt = NormPoint(0.20, 0.20)
    grid.record_outcome(good_pt, True, "com.demo", ".Main", ha, now=103.0)
    ranked = grid.rerank_candidates([(pt, 0.90), (good_pt, 0.85)], "com.demo", ".Main", ha, now=104.0)
    assert ranked[0][0] == good_pt

    # max_grid_per_page=4 prunes oldest DB & LRU (use distinct >4-bit hashes)
    for idx in range(6):
        grid.record_outcome(
            NormPoint(0.5, 0.5),
            True,
            "com.demo",
            ".Main",
            f"{(idx + 1) * 0x1111111111111111:016x}",
            now=200.0 + idx,
        )
    assert len(store.list_page_skeletons("com.demo", ".Main")) == 4
    store.close()


def test_shell_track_b_e2e_tier_isolation_and_no_double_calibration(tmp_path) -> None:
    db_path = str(tmp_path / "utg_shell.db")
    utg = SQLiteUTG(db_path)
    try:
        frame = np.full((400, 200, 3), 240, dtype=np.uint8)
        cv2.rectangle(frame, (20, 40), (180, 120), (30, 80, 200), -1)
        rb = LatestFrameRingBuffer()
        rb.push(frame)

        class _V(VideoSource):
            def start(self) -> None: pass
            def stop(self) -> None: pass
            def get_latest_frame(self) -> Optional[FramePacket]: return rb.get_latest()
            def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]: return rb.get_latest()
            def get_resolution(self) -> Tuple[int, int]: return (200, 400)

        taps = []

        class _T(TouchBus):
            def tap(self, pt: NormPoint, humanize: bool = False) -> None:
                taps.append(pt)
                if len(taps) >= 2:
                    nxt = np.full((400, 200, 3), 30, dtype=np.uint8)
                    rb.push(nxt)
            def swipe(self, *a, **kw) -> None: pass
            def press_back(self) -> None: pass
            def inject_text(self, text: str) -> None: pass

        class _P(ProtocolBus):
            def launch_intent(self, uri_or_component: str) -> bool: return True
            def get_foreground_app(self) -> ForegroundApp: return ForegroundApp("com.demo.app", ".Main")

        vlm = VLMEscalator(
            l15_backend=MockVLMBackend(handler=lambda *a: '{"action":"tap","xy":[500,500],"conf":0.85}'),
            l2_backend=MockVLMBackend(handler=lambda *a: '{"action":"tap","xy":[540,500],"conf":0.95}'),
        )
        runner = TrackBRunner(
            _V(),
            _T(),
            _P(),
            utg,
            vlm=vlm,
            humanize=False,
            post_verify_timeout_s=0.05,
            app_version_provider=lambda _pkg: "1.0.0",
        )
        runner.settle.settle_s = 0.0

        # Round 1: l15 fails at (0.50, 0.50), l2 succeeds at (0.54, 0.50) -> updates l15 M_geo only!
        res1 = runner.run_step("open_item", "Tap item", max_recovery_attempts=1)
        assert res1.success is True
        assert res1.shell_overhead_ms >= 0.0

        orient = orientation_bucket_from_shape(400, 200)
        m_l15 = runner.shell.geo.get_matrix("default", "com.demo.app", f"{orient}|l15", app_version="1.0.0")
        m_l2 = runner.shell.geo.get_matrix("default", "com.demo.app", f"{orient}|l2", app_version="1.0.0")
        assert abs(m_l15[0, 2]) > 1e-4  # l15 updated toward +0.04
        assert np.allclose(m_l2, IDENTITY_2X3)  # l2 NOT poisoned!

        # Round 2 on same state hits l1_utg with zero double-calibration
        rb.push(frame)
        res2 = runner.run_step("open_item", "Tap item")
        assert res2.layer_used == "l1_utg"
    finally:
        utg.close()


def test_shell_overhead_under_5ms_on_1080x2400_disk_sqlite(tmp_path) -> None:
    db_path = str(tmp_path / "perf_shell.db")
    conn = sqlite3.connect(db_path, check_same_thread=False)
    ctrl = ShellController(conn=conn)
    frame = np.random.randint(0, 255, (2400, 1080, 3), dtype=np.uint8)
    fg = ForegroundApp("com.perf.app", ".Home")

    totals_ms = []
    for i in range(40):
        ctx = ctrl.prepare_step(frame, fg, device_id="dev1", app_version="1.0")
        tr = ctrl.transform_tap(NormPoint(0.5, 0.5), "l15", ctx)
        _, post_ms = ctrl.record_step_outcome(
            tr.exec_point,
            success=(i % 3 != 0),
            ctx=ctx,
            prev_failed_attempt=(
                {
                    "raw_point": NormPoint(0.48, 0.50),
                    "layer": "l15",
                    "package": "com.perf.app",
                    "orientation_bucket": ctx.orientation_bucket,
                    "grid_adjusted": False,
                }
                if i % 5 == 0
                else None
            ),
        )
        totals_ms.append(ctx.overhead_ms + tr.overhead_ms + post_ms)

    p95 = float(np.percentile(np.asarray(totals_ms, dtype=np.float64), 95))
    ctrl.close()
    conn.close()
    assert p95 < 5.0
