"""Comprehensive offline regression suite for handoff defects N1-N8, A24, and E4."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pytest

from src.common.coords import NormPoint
from src.common.imaging import compute_grid_sig_384, compute_phash64
from src.common.tracer import SessionTracer
from src.common.types import ActionType, ForegroundApp, FramePacket
from src.l0_bus.interfaces import ProtocolBus, TouchBus, VideoSource
from src.l0_bus.ring_buffer import LatestFrameRingBuffer
from src.shell.controller import ShellController
from src.track_b.distiller import fgse_evaluate_candidate, induce_skill_cards, run_offline_distillation
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.runner import TrackBRunner
from src.track_b.skill_cards import SkillCard, SkillCardStore, SkillStep
from src.track_b.tree_ops import apply_delta_bundle, export_base_bundle, export_delta_bundle, merge_base_bundle
from src.track_b.vlm_escalator import MockVLMBackend, VLMEscalator


class _MutableVideo(VideoSource):
    def __init__(self, frame: np.ndarray) -> None:
        self.rb = LatestFrameRingBuffer()
        self.rb.push(frame)

    def push(self, frame: np.ndarray) -> None:
        self.rb.push(frame)

    def start(self) -> None: pass
    def stop(self) -> None: pass
    def get_latest_frame(self) -> Optional[FramePacket]: return self.rb.get_latest()
    def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]:
        return self.rb.get_latest()
    def get_resolution(self) -> Tuple[int, int]:
        pkt = self.rb.get_latest()
        assert pkt is not None
        return pkt.frame.shape[1], pkt.frame.shape[0]


class _MutatingTouch(TouchBus):
    def __init__(self, video: _MutableVideo, next_frame_fn=None) -> None:
        self.video = video
        self.next_frame_fn = next_frame_fn
        self.actions: List[str] = []

    def _advance(self, tag: str) -> None:
        self.actions.append(tag)
        if self.next_frame_fn is not None:
            self.video.push(self.next_frame_fn())

    def tap(self, pt: NormPoint, humanize: bool = False) -> None:
        self._advance("tap")

    def swipe(self, start: NormPoint, end: NormPoint, duration_ms: int = 250, steps: int = 10, humanize: bool = False) -> None:
        self._advance(f"swipe:{end.x:.2f},{end.y:.2f}:{duration_ms}")

    def long_press(self, pt: NormPoint, duration_ms: int = 600, humanize: bool = False) -> None:
        self._advance(f"long_press:{duration_ms}")

    def press_back(self) -> None:
        self._advance("back")

    def inject_text(self, text: str) -> None:
        self._advance("input")


class _Proto(ProtocolBus):
    def __init__(self, pkg: str = "audit.app", act: str = ".Main") -> None:
        self.fg = ForegroundApp(package=pkg, activity=act)

    def launch_intent(self, uri_or_component: str) -> bool: return True
    def get_foreground_app(self) -> ForegroundApp: return self.fg


def test_n1_masked_reject_never_falls_back_to_phash(tmp_path: Path) -> None:
    utg = SQLiteUTG(str(tmp_path / "n1.db"))
    try:
        a = np.full((480, 320, 3), 128, dtype=np.uint8)
        b = a.copy()
        b[:240] = 0
        b[240:] = 255
        sig_a = compute_grid_sig_384(a)
        sig_b = compute_grid_sig_384(b)
        mask_all = bytes([255]) * 48
        sid = utg.upsert_state("audit.app", ".Main", compute_phash64(a), grid_sig_384=sig_a, mask_static_384=mask_all)
        utg.upsert_edge(sid, "go_next", "tap", NormPoint(0.5, 0.5), confidence=0.99)
        utg.conn.execute("UPDATE edges SET succ_decayed=20, wilson95_lcb=0.9, beta_lcb90=0.9")
        utg.conn.commit()

        # Direct match_state_detailed must reject B (masked distance 0.5 > 0.0625)
        assert utg.match_state_detailed("audit.app", ".Main", compute_phash64(b), grid_sig_384=sig_b) is None
        assert utg.last_match_mechanism == "none"

        # Neither strict nor default runner may take l1_utg on B
        for strict in (True, False):
            video = _MutableVideo(b.copy())
            touch = _MutatingTouch(video, lambda: np.full((480, 320, 3), 64, dtype=np.uint8))
            vlm = VLMEscalator(l15_backend=MockVLMBackend('{"action":"tap","xy":[300,300],"conf":0.95}'))
            runner = TrackBRunner(video, touch, _Proto(), utg, vlm=vlm, humanize=False, strict_l1_gate=strict)
            runner.settle.settle_s = 0.0
            res = runner.run_step("go_next", "Tap next")
            assert res.layer_used != "l1_utg"

        # Legacy state without grid_sig_384 still uses phash64_legacy with d_masked=inf
        utg.upsert_state("legacy.app", ".Legacy", compute_phash64(a))
        leg = utg.match_state_detailed("legacy.app", ".Legacy", compute_phash64(a), grid_sig_384=sig_a)
        assert leg is not None and leg[1] == float("inf")
        assert utg.last_match_mechanism == "phash64_legacy"
    finally:
        utg.close()


def test_n2_online_writeback_persists_real_sig_and_multiframe_mask(tmp_path: Path) -> None:
    utg = SQLiteUTG(str(tmp_path / "n2.db"))
    try:
        base = np.full((240, 160, 3), 230, dtype=np.uint8)
        cv2.rectangle(base, (10, 10), (150, 50), (30, 80, 200), -1)  # static header

        f1 = base.copy()
        f1[100:180, 20:140] = 20
        f2 = base.copy()
        f2[100:180, 20:140] = 200  # dynamic middle region

        after = np.full((240, 160, 3), 50, dtype=np.uint8)

        video = _MutableVideo(f1)
        touch = _MutatingTouch(video, lambda: after)
        vlm = VLMEscalator(l15_backend=MockVLMBackend('{"action":"tap","xy":[500,500],"conf":0.95}'))
        runner = TrackBRunner(video, touch, _Proto("com.n2.app", ".Main"), utg, vlm=vlm, humanize=False)
        runner.settle.settle_s = 0.0

        runner.run_step("open_item", "Open item")
        row1 = utg.conn.execute("SELECT grid_sig_384, mask_static_384 FROM states WHERE package='com.n2.app' ORDER BY id ASC").fetchone()
        assert row1[0] is not None and len(row1[0]) == 48
        # Only 1 sample so far -> must NOT fabricate a fake all-static mask
        assert row1[1] is None

        video.push(f2)
        runner.run_step("open_item_2", "Open item 2")
        rows = utg.conn.execute("SELECT grid_sig_384, mask_static_384 FROM states WHERE package='com.n2.app' AND mask_static_384 IS NOT NULL").fetchall()
        assert len(rows) >= 1
        mask = rows[-1][1]
        assert len(mask) == 48
        # Real multi-frame mask has both static bits (header) and dynamic zero bits (middle), never fake all-0xff
        assert mask != bytes([255]) * 48
        assert any(b != 0 for b in mask)
    finally:
        utg.close()


def test_n3_and_a24_bundle_roundtrip_idempotency_and_action_params(tmp_path: Path) -> None:
    a = SQLiteUTG(str(tmp_path / "a.db"))
    b = SQLiteUTG(str(tmp_path / "b.db"))
    try:
        sig = b"\xaa" * 48
        mask = b"\xf0" * 48
        sid = a.upsert_state("audit.app", ".Main", 0x1234, grid_sig_384=sig, mask_static_384=mask, wgrid_quant=b"\x01" * 384)
        a.upsert_edge(
            sid,
            "swipe_feed",
            "swipe",
            NormPoint(0.5, 0.8),
            dst_state_id=sid,
            confidence=0.92,
            edge_class="PARAM_DYNAMIC",
            is_mse=True,
            slot_schema="feed",
            action_params={"end_x": 0.5, "end_y": 0.2, "duration_ms": 320},
        )
        a.conn.execute("UPDATE edges SET succ_decayed=20, wilson95_lcb=0.8, beta_lcb90=0.8 WHERE src_state_id=?", (sid,))
        a.conn.commit()

        bundle = export_base_bundle(a, None)
        merge_base_bundle(b, None, bundle)
        # Re-import same bundle 2 more times -> idempotent hit_count & succ_decayed
        merge_base_bundle(b, None, bundle)
        merge_base_bundle(b, None, bundle)

        edge = b.lookup_edge(1, "swipe_feed")
        assert edge is not None
        assert edge.edge_class == "PARAM_DYNAMIC"
        assert edge.is_mse is True
        assert edge.slot_schema == "feed"
        assert edge.succ_decayed == 20.0
        assert edge.wilson95_lcb == 0.8
        assert edge.hit_count == 1
        assert edge.action_params == {"end_x": 0.5, "end_y": 0.2, "duration_ms": 320}

        st = b.conn.execute("SELECT grid_sig_384, mask_static_384, wgrid_quant FROM states WHERE id=1").fetchone()
        assert bytes(st[0]) == sig and bytes(st[1]) == mask and bytes(st[2]) == b"\x01" * 384

        # Incomplete legacy swipe edge (no action_params) must be conservatively rejected by L1
        c = SQLiteUTG(str(tmp_path / "c.db"))
        try:
            frame = np.full((240, 160, 3), 200, dtype=np.uint8)
            sid_c = c.upsert_state("audit.app", ".Main", compute_phash64(frame), grid_sig_384=compute_grid_sig_384(frame), mask_static_384=bytes([255]) * 48)
            c.upsert_edge(sid_c, "legacy_swipe", "swipe", NormPoint(0.5, 0.8), confidence=0.95)
            video = _MutableVideo(frame)
            touch = _MutatingTouch(video, lambda: np.full((240, 160, 3), 80, dtype=np.uint8))
            vlm = VLMEscalator(l15_backend=MockVLMBackend('{"action":"tap","xy":[100,100],"conf":0.9}'))
            runner = TrackBRunner(video, touch, _Proto(), c, vlm=vlm, humanize=False)
            runner.settle.settle_s = 0.0
            res = runner.run_step("legacy_swipe", "Swipe up")
            assert res.layer_used != "l1_utg"
        finally:
            c.close()
    finally:
        a.close()
        b.close()


def test_n4_revoked_skill_cannot_resurrect_without_new_post_revocation_evidence(tmp_path: Path) -> None:
    utg = SQLiteUTG(str(tmp_path / "n4.db"))
    try:
        # Fail-closed empty FGSE
        empty_card = SkillCard(skill_id="sk_empty", package="audit.app")
        assert fgse_evaluate_candidate(empty_card, [], [], [])["passed"] is False

        for sess in ("s1", "s2"):
            utg.record_trace_staging(sess, 0, "audit.app", ".Main", "open_wifi", "tap", "l15", True, True, {"prompt": "Open Wi-Fi"})
        first = run_offline_distillation(utg, n_min=2)
        assert first["skills_stored"] == 1
        sid = first["skill_ids"][0]
        store = SkillCardStore(utg.conn)
        for idx in range(3):
            store.record_falsification(sid, observation_id=f"obs_{idx}")

        before = store.list_skill_cards(only_certified=False)[0]
        assert before.fgse_passed is False and before.falsified_count == 3 and before.revoked_at > 0

        # Re-distill with no new evidence -> must stay revoked
        second = run_offline_distillation(utg, n_min=2)
        assert second["revoked_preserved"] == 1
        after = store.list_skill_cards(only_certified=False)[0]
        assert after.fgse_passed is False and after.falsified_count == 3

        # Re-distill AFTER 2 new post-revocation sessions -> cleanly recertifies and resets falsified_count=0
        for sess in ("s3_new", "s4_new"):
            utg.record_trace_staging(sess, 0, "audit.app", ".Main", "open_wifi", "tap", "l15", True, True, {"prompt": "Open Wi-Fi"})
        third = run_offline_distillation(utg, n_min=2)
        assert third["skills_stored"] == 1
        reval = store.list_skill_cards(only_certified=True)[0]
        assert reval.fgse_passed is True and reval.falsified_count == 0 and reval.revoked_at == 0.0
    finally:
        utg.close()


def test_n5_n6_n7_distillation_dedup_and_single_observation_falsification(tmp_path: Path) -> None:
    # N5: different intents on same activity must not merge
    cards = induce_skill_cards(
        {
            "s1": [{"package": "audit.app", "activity": ".Main", "intent_key": "open_wifi", "action": "tap", "prompt": "Open Wi-Fi", "success": True}],
            "s2": [{"package": "audit.app", "activity": ".Main", "intent_key": "open_display", "action": "tap", "prompt": "Open Display", "success": True}],
        },
        n_min=2,
    )
    assert cards == []

    # N6: staging + SessionTracer JSONL from same session_uuid must count as 1 session, not 2
    utg = SQLiteUTG(str(tmp_path / "n6.db"))
    try:
        trace_dir = tmp_path / "trace"
        tracer = SessionTracer(str(trace_dir), save_images=False)
        video = _MutableVideo(np.full((200, 120, 3), 210, dtype=np.uint8))
        touch = _MutatingTouch(video, lambda: np.full((200, 120, 3), 40, dtype=np.uint8))
        vlm = VLMEscalator(l15_backend=MockVLMBackend('{"action":"tap","xy":[500,500],"conf":0.95}'))
        runner = TrackBRunner(video, touch, _Proto("audit.app", ".Main"), utg, vlm=vlm, humanize=False, tracer=tracer)
        runner.settle.settle_s = 0.0
        runner.run_step("open_wifi", "Open Wi-Fi")

        # Renamed copy of JSONL must also deduplicate
        copy_jsonl = tmp_path / "renamed_copy.jsonl"
        copy_jsonl.write_text((trace_dir / "trace.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

        res1 = run_offline_distillation(utg, trace_jsonl_path=str(trace_dir / "trace.jsonl"), n_min=2)
        res2 = run_offline_distillation(utg, trace_jsonl_path=str(copy_jsonl), n_min=2)
        assert res1["sessions_seen"] == 1 and res1["skills_stored"] == 0
        assert res2["sessions_seen"] == 1 and res2["skills_stored"] == 0
    finally:
        utg.close()

    # N7: 2-step skill returning 2 hints in 1 observation increments falsified_count by 1 (not 2)
    utg7 = SQLiteUTG(str(tmp_path / "n7.db"))
    try:
        store = SkillCardStore(utg7.conn)
        store.upsert_skill_card(
            SkillCard(
                skill_id="sk_two_step",
                package="audit.app",
                activity=".Main",
                title="Open Wi-Fi",
                fgse_passed=True,
                steps=[
                    SkillStep(0, "open_wifi", "tap", "Open Wi-Fi"),
                    SkillStep(1, "open_wifi_sub", "tap", "Open Wi-Fi details"),
                ],
            )
        )
        f_before = np.full((200, 120, 3), 220, dtype=np.uint8)
        cv2.rectangle(f_before, (10, 10), (110, 80), (20, 60, 200), -1)
        f_after = np.full((200, 120, 3), 220, dtype=np.uint8)
        cv2.circle(f_after, (60, 140), 40, (20, 180, 60), -1)
        video = _MutableVideo(f_before)
        touch = _MutatingTouch(video, lambda: f_after.copy())
        vlm = VLMEscalator(
            l15_backend=MockVLMBackend(lambda p, i, z: '{"action":"tap","xy":[500,500],"conf":0.95,"hint_applicable":false}'),
            l2_backend=MockVLMBackend(lambda p, i, z: '{"action":"tap","xy":[500,500],"conf":0.95,"hint_applicable":false}'),
        )
        runner = TrackBRunner(video, touch, _Proto("audit.app", ".Main"), utg7, vlm=vlm, humanize=False)
        runner.settle.settle_s = 0.0
        runner.run_step("open_wifi", "Open Wi-Fi")
        c = store.list_skill_cards(only_certified=False)[0]
        assert c.falsified_count == 1
        assert c.fgse_passed is True
    finally:
        utg7.close()


def test_n8_atomic_bundle_merge_rolls_back_all_stores_on_invalid_skill(tmp_path: Path) -> None:
    src = SQLiteUTG(str(tmp_path / "src.db"))
    dst = SQLiteUTG(str(tmp_path / "dst.db"))
    try:
        src.upsert_state("audit.app", ".Main", 0x123)
        base = export_base_bundle(src, None)
        base["skill_cards"] = [{"skill_id": "bad_card", "package": "audit.app", "steps": [{"not_a_field": True}]}]
        with pytest.raises(ValueError, match="unknown SkillStep"):
            merge_base_bundle(dst, None, base)
        assert dst.conn.execute("SELECT COUNT(*) FROM states").fetchone()[0] == 0
        assert dst.conn.in_transaction is False

        delta = export_delta_bundle(src, None)
        delta["skill_cards"] = [{"skill_id": "bad_card", "package": "audit.app", "steps": [{"not_a_field": True}]}]
        from src.track_b.tree_ops import compute_bundle_checksum

        delta["checksum"] = compute_bundle_checksum(delta)
        with pytest.raises(ValueError, match="unknown SkillStep"):
            apply_delta_bundle(dst, None, delta)
        assert dst.conn.execute("SELECT COUNT(*) FROM states").fetchone()[0] == 0
        assert dst.conn.in_transaction is False
    finally:
        src.close()
        dst.close()


def test_e4_probe_emits_layered_capabilities(capsys) -> None:
    from src.cli import cmd_probe

    rc = cmd_probe()
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert "capabilities" in out and "capability_reasons" in out
    for k in ("runtime", "transport", "decoder", "ocr", "agent_step", "autonomous_vlm"):
        assert k in out["capabilities"]
        assert k in out["capability_reasons"]
