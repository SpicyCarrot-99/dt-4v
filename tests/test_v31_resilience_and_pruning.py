"""Tests for v3.1 scrcpy auto-reconnect, bridge screen/insets parsers, UTG pruning & delta."""
from __future__ import annotations

import os
import tempfile

from src.common.coords import NormPoint
from src.l0_bus.protocol_bridge import (
    AdbProtocolBridge,
    parse_safe_insets_from_dumpsys,
    parse_screen_on_from_dumpsys,
)
from src.l0_bus.scrcpy_pipe import ScrcpyVideoPipe
from src.track_b.l1_utg import SQLiteUTG


def test_scrcpy_pipe_reconnect_opt_in_default_and_success_exhaustion() -> None:
    pipe_default = ScrcpyVideoPipe(adb_path="", server_path="")
    assert pipe_default.auto_reconnect is False
    assert pipe_default.reconnect_count == 0

    attempts = [0]
    pipe = ScrcpyVideoPipe(
        adb_path="",
        server_path="",
        auto_reconnect=True,
        max_reconnect_attempts=3,
        reconnect_backoff_s=0.0,
    )

    def hook_ok() -> bool:
        attempts[0] += 1
        return attempts[0] >= 2

    pipe._reconnect_hook = hook_ok
    assert pipe._attempt_reconnect() is True
    assert pipe.reconnect_count == 1
    assert attempts[0] == 2

    pipe._reconnect_hook = lambda: False
    assert pipe._attempt_reconnect() is False
    assert pipe.reconnect_count == 1


def test_parse_screen_on_and_safe_insets(monkeypatch) -> None:
    assert parse_screen_on_from_dumpsys("mWakefulness=Awake") is True
    assert parse_screen_on_from_dumpsys("Display Power: state=ON") is True
    assert parse_screen_on_from_dumpsys("mScreenOn=true") is True
    assert parse_screen_on_from_dumpsys("mWakefulness=Asleep") is False
    assert parse_screen_on_from_dumpsys("mWakefulness=Dozing") is False
    assert parse_screen_on_from_dumpsys("Display Power: state=OFF") is False
    assert parse_screen_on_from_dumpsys("mScreenOn=false") is False
    assert parse_screen_on_from_dumpsys("") is True

    dumpsys_win = (
        "DisplayCutout{insets=Rect(0, 88 - 0, 0)}\n"
        "statusBars frame=[0,0][1080,88]\n"
        "navigationBars frame=[0,2268][1080,2400]\n"
    )
    top, bottom, left, right = parse_safe_insets_from_dumpsys(dumpsys_win, 1080, 2400)
    assert abs(top - (88 / 2400.0)) < 1e-4
    assert abs(bottom - (132 / 2400.0)) < 1e-4
    assert left == 0.0 and right == 0.0

    bridge = AdbProtocolBridge(adb_path="adb")
    monkeypatch.setattr(bridge, "_adb_shell", lambda *a, **kw: "mWakefulness=Asleep" if "power" in a else dumpsys_win)
    assert bridge.is_screen_on() is False
    assert bridge.get_safe_area_insets()[0] > 0.0


def test_prune_inactive_states_and_match_skips_pruned() -> None:
    with tempfile.TemporaryDirectory() as td:
        utg = SQLiteUTG(os.path.join(td, "utg.db"))
        try:
            s1 = utg.upsert_state("com.app", ".Main", 0x0001)
            s2 = utg.upsert_state("com.app", ".Main", 0x0002)
            s3 = utg.upsert_state("com.app", ".Main", 0x0003)
            pruned = utg.prune_inactive_states(max_nodes_per_bucket=2)
            assert pruned == 1

            # s1 (oldest) is deactivated, so match_state_detailed skips it
            assert utg.match_state_detailed("com.app", ".Main", 0x0001, max_hamming=0) is None
            assert utg.match_state_detailed("com.app", ".Main", 0x0002, max_hamming=0)[0] == s2
            assert utg.match_state_detailed("com.app", ".Main", 0x0003, max_hamming=0)[0] == s3
        finally:
            utg.close()


def test_export_delta_snapshot_and_merge_commit_false_rollback() -> None:
    with tempfile.TemporaryDirectory() as td:
        utg = SQLiteUTG(os.path.join(td, "u1.db"))
        utg2 = SQLiteUTG(os.path.join(td, "u2.db"))
        try:
            s1 = utg.upsert_state("com.app", ".Main", 0x1111)
            utg.upsert_edge(s1, "old_edge", "tap", NormPoint(0.2, 0.2))
            utg.conn.execute("UPDATE edges SET updated_at = 100.0 WHERE intent_key='old_edge'")
            utg.conn.execute("UPDATE states SET last_active_ts = 100.0 WHERE id=?", (s1,))
            utg.conn.commit()

            s2 = utg.upsert_state("com.app", ".Main", 0x2222)
            utg.upsert_edge(s2, "new_edge", "tap", NormPoint(0.5, 0.5))

            delta = utg.export_delta_snapshot(since_ts=1000.0)
            assert delta["delta"] is True
            assert len(delta["edges"]) == 1 and delta["edges"][0]["intent_key"] == "new_edge"

            utg2.merge_utg_snapshot(delta, commit=False)
            utg2.conn.rollback()
            assert utg2.get_utg_summary()["edge_count"] == 0
        finally:
            utg.close()
            utg2.close()
