"""Tests for v3.1 intent clustering, real FGSE gating, pruning, delta checksum/SAVEPOINT, and eval_replay."""
from __future__ import annotations

import time

import pytest

from bench.eval_replay import run_eval
from src.common.coords import NormPoint
from src.shell.controller import ShellController
from src.track_b.distiller import run_offline_distillation
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.skill_cards import SkillCardStore
from src.track_b.tree_ops import apply_delta_bundle, export_delta_bundle


def test_same_activity_multi_intent_clustering_and_fgse_rejection(tmp_path) -> None:
    utg = SQLiteUTG(str(tmp_path / "cluster.db"))
    try:
        # 2 distinct tasks on the SAME (package, activity)
        for sess in ("w1", "w2"):
            utg.record_trace_staging(
                session_id=sess, step_idx=0, package="com.app", activity=".Main",
                intent_key="open_wifi", action="tap", layer_used="l2",
                success=True, state_changed=True, params={"prompt": "Tap Wi-Fi"},
            )
        for sess in ("b1", "b2"):
            utg.record_trace_staging(
                session_id=sess, step_idx=0, package="com.app", activity=".Main",
                intent_key="toggle_bluetooth", action="tap", layer_used="l2",
                success=True, state_changed=True, params={"prompt": "Tap Bluetooth"},
            )
        # Failing task on same (package, activity) -> rejected by real FGSE
        for sess in ("f1", "f2"):
            utg.record_trace_staging(
                session_id=sess, step_idx=0, package="com.app", activity=".Main",
                intent_key="broken_action", action="tap", layer_used="l2",
                success=False, state_changed=False, params={"prompt": "Tap Broken"},
            )

        # Also seed 12 states to verify max_nodes_per_bucket pruning
        for i in range(12):
            utg.upsert_state("com.app", ".Main", 1000 + i)

        res = run_offline_distillation(utg, n_min=2, max_nodes_per_bucket=10)
        assert res["skills_stored"] == 2
        assert res["states_pruned"] == 2
        cards = SkillCardStore(utg.conn).list_skill_cards(package="com.app")
        assert len(cards) == 2
        assert len({c.skill_id for c in cards}) == 2
    finally:
        utg.close()


def test_delta_bundle_checksum_tamper_and_savepoint_rollback(tmp_path) -> None:
    src_utg = SQLiteUTG(str(tmp_path / "src.db"))
    dst_utg = SQLiteUTG(str(tmp_path / "dst.db"))
    try:
        src_shell = ShellController(conn=src_utg.conn)
        dst_shell = ShellController(conn=dst_utg.conn)
        t0 = time.time() - 10.0
        sid = src_utg.upsert_state("com.app", ".Main", 0x1234)
        src_utg.upsert_edge(sid, "open_wifi", "tap", NormPoint(0.5, 0.5), dst_state_id=sid, confidence=0.9)

        bundle = export_delta_bundle(src_utg, src_shell, since_ts=t0)
        assert bundle["delta"] is True and bundle["checksum"]

        # 1. Tampered checksum rejected before any write
        tampered = dict(bundle)
        tampered["checksum"] = "0" * 64
        with pytest.raises(ValueError, match="checksum"):
            apply_delta_bundle(dst_utg, dst_shell, tampered)
        assert dst_utg.get_utg_summary()["state_count"] == 0

        # 2. Mid-batch error triggers SAVEPOINT rollback (0 partial rows)
        bad_utg_bundle = dict(bundle)
        bad_utg_bundle["skill_cards"] = [{"skill_id": "sk1", "package": "com.app", "steps": [{"bad_field": 1}]}]
        from src.track_b.tree_ops import compute_bundle_checksum

        bad_utg_bundle["checksum"] = compute_bundle_checksum(bad_utg_bundle)
        with pytest.raises(ValueError):
            apply_delta_bundle(dst_utg, dst_shell, bad_utg_bundle)
        assert dst_utg.get_utg_summary()["state_count"] == 0

        # 3. Valid delta bundle applies cleanly
        applied = apply_delta_bundle(dst_utg, dst_shell, bundle)
        assert applied["utg"]["states_added"] == 1
        assert dst_utg.get_utg_summary()["edge_count"] == 1
    finally:
        src_utg.close()
        dst_utg.close()


def test_eval_replay_passes() -> None:
    res = run_eval()
    assert res["passed"] is True
    assert res["vlm_calls_v31"] < res["vlm_calls_baseline"]
