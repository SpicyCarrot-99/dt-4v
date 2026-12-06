"""Tests for v3.0 stats, 384-bit masked UTG matching, legacy DB migration, and route classification."""
from __future__ import annotations

import os
import sqlite3
import tempfile

import numpy as np
import pytest

from src.common.coords import NormPoint
from src.common.imaging import (
    compute_grid_sig_384,
    compute_phash64,
    compute_static_mask_from_frames,
    masked_hamming_ratio,
)
from src.shell.stats import (
    beta_lcb90,
    classify_route_track,
    edge_route_lcb,
    time_decay_factor,
    wilson95_lcb,
)
from src.track_b.l1_utg import SQLiteUTG


def test_stats_beta_lcb90_wilson_and_decay() -> None:
    assert abs(beta_lcb90(1, 0) - 0.1958) <= 0.005
    assert abs(beta_lcb90(3, 0) - 0.4161) <= 0.005
    assert beta_lcb90(1, 0) < beta_lcb90(3, 0) < beta_lcb90(8, 0) < beta_lcb90(45, 5) < 1.0
    assert beta_lcb90(4, 1) < beta_lcb90(18, 2) < beta_lcb90(45, 5)

    assert wilson95_lcb(0, 0) == 0.0
    assert 0.0 < wilson95_lcb(8, 10) < 0.8
    assert time_decay_factor(14.0, 14.0) == pytest.approx(0.5)
    assert time_decay_factor(-5.0, 14.0) == pytest.approx(1.0)

    p_route, w95, b90 = edge_route_lcb(10.0, 0.0)
    assert p_route == min(w95, b90)
    with pytest.raises(ValueError):
        wilson95_lcb(float("nan"), 10.0)
    with pytest.raises(ValueError):
        beta_lcb90(float("inf"), 1.0)


def test_classify_route_track() -> None:
    assert classify_route_track(0.05, 0.75, 12.0, "STATIC_NAV", False, False, False) == "L1_REFLEX"
    assert classify_route_track(0.05, 0.75, 12.0, "STATIC_NAV", False, False, True) == "L2_SOFT_HINT"
    assert classify_route_track(0.05, 0.75, 12.0, "STATIC_NAV", True, False, False) == "L2_SOFT_HINT"
    assert classify_route_track(0.10, 0.50, 5.0) == "L2_SOFT_HINT"
    assert classify_route_track(0.30, 0.10, 2.0, has_certified_skill=True) == "L2_SOFT_HINT"
    assert classify_route_track(0.30, 0.10, 2.0) == "L3_EXPLORE"


def test_masked_384_matching_under_55_percent_feed_noise() -> None:
    rng = np.random.default_rng(42)
    base = np.zeros((480, 320, 3), dtype=np.uint8)
    base[:120, :, :] = 200  # static header
    base[400:, :, :] = 180  # static nav bar

    frames = []
    for _ in range(5):
        f = base.copy()
        # 55% middle feed noise
        f[120:384, :, :] = rng.integers(0, 256, size=(264, 320, 3), dtype=np.uint8)
        frames.append(f)

    mask_384, wgrid = compute_static_mask_from_frames(frames)
    assert len(mask_384) == 48
    assert len(wgrid) == 384

    sig_a = compute_grid_sig_384(frames[0])
    sig_b = compute_grid_sig_384(frames[1])
    assert len(sig_a) == 48
    d_masked = masked_hamming_ratio(sig_a, sig_b, mask_384)
    assert d_masked <= 0.0625

    with pytest.raises(ValueError):
        masked_hamming_ratio(b"short", sig_b)


def test_legacy_v21_db_migration_corrupt_blob_and_staging() -> None:
    with tempfile.TemporaryDirectory() as td:
        db_path = os.path.join(td, "legacy.db")
        conn = sqlite3.connect(db_path)
        conn.execute(
            "CREATE TABLE states (id INTEGER PRIMARY KEY AUTOINCREMENT, package TEXT NOT NULL, activity TEXT NOT NULL, phash TEXT NOT NULL, created_at REAL NOT NULL, UNIQUE(package, activity, phash))"
        )
        conn.execute(
            "CREATE TABLE edges (id INTEGER PRIMARY KEY AUTOINCREMENT, src_state_id INTEGER NOT NULL, intent_key TEXT NOT NULL, action TEXT NOT NULL, norm_x REAL, norm_y REAL, roi_json TEXT, anchor_text TEXT DEFAULT '', dst_state_id INTEGER, confidence REAL DEFAULT 1.0, hit_count INTEGER DEFAULT 1, fail_count INTEGER DEFAULT 0, updated_at REAL NOT NULL, UNIQUE(src_state_id, intent_key))"
        )
        conn.execute(
            "INSERT INTO states (package, activity, phash, created_at) VALUES ('com.a', '.Main', '0000000000000000', 1.0)"
        )
        conn.commit()
        conn.close()

        utg = SQLiteUTG(db_path)
        try:
            # Corrupt blob should be safely skipped, falling back to pHash64
            utg.conn.execute("UPDATE states SET grid_sig_384=X'DEADBEEF' WHERE id=1")
            utg.conn.commit()
            res = utg.match_state_detailed("com.a", ".Main", 0, grid_sig_384=b"\x00" * 48)
            assert res is not None and res[0] == 1

            sid = utg.upsert_state("com.a", ".Main", 0x1234, grid_sig_384=b"\x00" * 48, mask_static_384=b"\xff" * 48)
            utg.upsert_edge(sid, "tap_ok", "tap", NormPoint(0.5, 0.5))
            edge = utg.lookup_edge(sid, "tap_ok")
            assert edge is not None and edge.wilson95_lcb > 0.0 and edge.beta_lcb90 > 0.0

            utg.record_trace_staging("sess1", 1, "com.a", ".Main", "tap_ok", "tap", "l1_utg", True, True, {"k": "v"})
            rows = utg.list_staging_traces()
            assert len(rows) == 1 and rows[0]["session_id"] == "sess1"
        finally:
            utg.close()
