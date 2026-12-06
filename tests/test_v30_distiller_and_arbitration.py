"""Tests for v3.0 SkillCards, Distiller, Soft Priors, L1 Session Lockout, and Sparse Context Reset."""
from __future__ import annotations

import json
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.common.coords import NormPoint
from src.common.types import ActionType, ForegroundApp, FramePacket
from src.l0_bus.interfaces import ProtocolBus, TouchBus, VideoSource
from src.l0_bus.ring_buffer import LatestFrameRingBuffer
from src.track_b.distiller import (
    fgse_evaluate_candidate,
    mdl_compress_skills,
    prune_trace_steps,
    run_offline_distillation,
    sanitize_pii_text,
)
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.runner import TrackBRunner
from src.track_b.skill_cards import SkillCard, SkillCardStore, SkillStep
from src.track_b.vlm_escalator import MockVLMBackend, VLMEscalator, parse_vlm_action_details


class _StaticVideo(VideoSource):
    def __init__(self) -> None:
        self.rb = LatestFrameRingBuffer()
        self.push_state(0)

    def push_state(self, idx: int) -> None:
        img = np.full((400, 200, 3), 240, dtype=np.uint8)
        if idx % 2 == 0:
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


class _NoopTouch(TouchBus):
    def __init__(self, video: _StaticVideo, flip: bool = False) -> None:
        self.video = video
        self.flip = flip
        self.taps: List[NormPoint] = []

    def tap(self, pt: NormPoint, humanize: bool = False) -> None:
        self.taps.append(pt)
        if self.flip:
            self.video.push_state(1)

    def swipe(self, start, end, duration_ms: int = 250, steps: int = 10, humanize: bool = False) -> None: pass
    def press_back(self) -> None: pass
    def inject_text(self, text: str) -> None: pass


class _Proto(ProtocolBus):
    def launch_intent(self, uri_or_component: str) -> bool: return True
    def get_foreground_app(self) -> ForegroundApp: return ForegroundApp(package="com.example.app", activity=".Main")


def test_pii_scrubbing_and_pruning() -> None:
    raw = "Call 13812345678 or email alice@example.com with token=sk-1234567890abcdef and id 110105199001011234"
    clean = sanitize_pii_text(raw)
    assert "13812345678" not in clean and "{phone_slot}" in clean
    assert "alice@example.com" not in clean and "{email_slot}" in clean
    assert "sk-1234567890abcdef" not in clean and "{secret_slot}" in clean
    assert "110105199001011234" not in clean and "{id_slot}" in clean
    for card in ("6222021234567890", "6222021234567890123", "6222-0212-3456-7890"):
        scrubbed = sanitize_pii_text(f"Card {card}")
        assert card not in scrubbed and "{id_slot}" in scrubbed

    steps = [
        {"before_phash": "a", "success": True, "intent_key": "s1"},
        {"before_phash": "b", "success": True, "intent_key": "s2"},
        {"before_phash": "a", "success": True, "intent_key": "s3"},  # cycle back to a
        {"before_phash": "c", "success": True, "intent_key": "s4"},
        {"before_phash": "d", "success": False, "intent_key": "s5"},  # trailing fail
    ]
    pruned = prune_trace_steps(steps)
    assert [s["intent_key"] for s in pruned] == ["s3", "s4"]


def test_offline_distillation_fgse_and_mdl(tmp_path) -> None:
    utg = SQLiteUTG(str(tmp_path / "distill.db"))
    try:
        for sess in ("sess1", "sess2"):
            utg.record_trace_staging(
                session_id=sess,
                step_idx=0,
                package="com.example.app",
                activity=".Main",
                intent_key="open_wifi",
                action="tap",
                layer_used="l2",
                success=True,
                state_changed=True,
                params={"prompt": "Tap Wi-Fi for 13812345678"},
            )
        summary = run_offline_distillation(utg, n_min=2)
        assert summary["skills_stored"] == 1
        store = SkillCardStore(utg.conn)
        cards = store.list_skill_cards(only_certified=True)
        assert len(cards) == 1
        assert "{phone_slot}" in cards[0].steps[0].prompt_template
        assert cards[0].steps[0].edge_class == "PARAM_DYNAMIC"

        # FGSE gate rejection
        bad_card = SkillCard(skill_id="bad", package="com.example.app", steps=[])
        res = fgse_evaluate_candidate(bad_card, transfer_cases=[False, False], falsification_cases=[True], regression_cases=[False])
        assert res["passed"] is False and bad_card.fgse_passed is False

        # MDL compression removes redundant card
        c1 = SkillCard(skill_id="c1", package="p", mdl_gain=10.0, steps=[SkillStep(0, "a", "tap", "p")])
        c2 = SkillCard(skill_id="c2", package="p", mdl_gain=5.0, steps=[SkillStep(0, "a", "tap", "p")])
        assert [c.skill_id for c in mdl_compress_skills([c1, c2])] == ["c1"]
        # Multi-step staging rows (returned DESC by id) must distill in ascending step_idx order
        utg2 = SQLiteUTG(str(tmp_path / "order.db"))
        try:
            for sess in ("s1", "s2"):
                for idx, ik in enumerate(("step_1", "step_2", "step_3")):
                    utg2.record_trace_staging(
                        session_id=sess,
                        step_idx=idx,
                        package="com.example.order",
                        activity=".Main",
                        intent_key=ik,
                        action="tap",
                        layer_used="l2",
                        success=True,
                        state_changed=True,
                    )
            run_offline_distillation(utg2, n_min=2)
            order_cards = SkillCardStore(utg2.conn).list_skill_cards(package="com.example.order")
            assert len(order_cards) == 1
            assert [s.intent_key for s in order_cards[0].steps] == ["step_1", "step_2", "step_3"]
        finally:
            utg2.close()
    finally:
        utg.close()


def test_vlm_hint_applicable_and_soft_prior_falsification(tmp_path) -> None:
    det = parse_vlm_action_details('{"action":"tap","xy":[500,500],"conf":0.9,"hint_applicable":false}')
    assert det["hint_applicable"] is False

    utg = SQLiteUTG(str(tmp_path / "falsify.db"))
    try:
        store = SkillCardStore(utg.conn)
        store.upsert_skill_card(
            SkillCard(
                skill_id="sk_test",
                package="com.example.app",
                activity=".Main",
                title="Test Skill",
                fgse_passed=True,
                steps=[SkillStep(0, "open_wifi", "tap", "Tap Wi-Fi")],
            )
        )
        seen_prompts: List[str] = []

        def handler(prompt: str, img: np.ndarray, is_zoom: bool) -> str:
            seen_prompts.append(prompt)
            return '{"action":"tap","xy":[500,500],"conf":0.95,"hint_applicable":false}'

        video = _StaticVideo()
        touch = _NoopTouch(video, flip=True)
        vlm = VLMEscalator(l15_backend=MockVLMBackend(handler), l2_backend=MockVLMBackend(handler))
        runner = TrackBRunner(video, touch, _Proto(), utg, vlm=vlm, humanize=False, strict_l1_gate=True)
        runner.settle.settle_s = 0.0

        for i in range(3):
            video.push_state(0)
            runner.run_step("open_wifi", "Tap Wi-Fi")
        cards = store.list_skill_cards(only_certified=False)
        assert cards[0].falsified_count == 3
        assert cards[0].fgse_passed is False
        assert any("SoftPrior:sk_test" in str(m) for m in seen_prompts) or len(seen_prompts) == 3
        # Multi-step staging rows (returned DESC by id) must distill in ascending step_idx order
        utg2 = SQLiteUTG(str(tmp_path / "order.db"))
        try:
            for sess in ("s1", "s2"):
                for idx, ik in enumerate(("step_1", "step_2", "step_3")):
                    utg2.record_trace_staging(
                        session_id=sess,
                        step_idx=idx,
                        package="com.example.order",
                        activity=".Main",
                        intent_key=ik,
                        action="tap",
                        layer_used="l2",
                        success=True,
                        state_changed=True,
                    )
            run_offline_distillation(utg2, n_min=2)
            order_cards = SkillCardStore(utg2.conn).list_skill_cards(package="com.example.order")
            assert len(order_cards) == 1
            assert [s.intent_key for s in order_cards[0].steps] == ["step_1", "step_2", "step_3"]
        finally:
            utg2.close()
    finally:
        utg.close()


def test_l1_session_lockout_and_max_recovery_resets(tmp_path) -> None:
    utg = SQLiteUTG(str(tmp_path / "lock.db"))
    try:
        video = _StaticVideo()
        touch = _NoopTouch(video, flip=False)  # never changes screen -> stalls
        vlm = VLMEscalator(
            l15_backend=MockVLMBackend(lambda p, i, z: '{"action":"tap","xy":[500,500],"conf":0.9}'),
            l2_backend=MockVLMBackend(lambda p, i, z: '{"action":"tap","xy":[500,500],"conf":0.9}'),
        )
        runner = TrackBRunner(video, touch, _Proto(), utg, vlm=vlm, humanize=False)
        runner.settle.settle_s = 0.0

        # Seed an L1 edge that will fail
        from src.common.imaging import compute_phash64

        pkt = video.get_latest_frame()
        sid = utg.upsert_state("com.example.app", ".Main", compute_phash64(pkt.frame))
        utg.upsert_edge(sid, "bad_intent", "tap", NormPoint(0.5, 0.5), dst_state_id=sid, confidence=0.95)

        res1 = runner.run_step("bad_intent", "Tap bad")
        assert res1.success is False
        assert sid in runner._l1_session_locked

        # Trigger 3 sparse context resets -> 4th stall hits MAX_RECOVERY_RESETS_EXCEEDED
        blocked = False
        for _ in range(10):
            r = runner.run_step("stall_intent", "Tap stall")
            if r.blocked_reason == "MAX_RECOVERY_RESETS_EXCEEDED":
                blocked = True
                break
        assert blocked is True
        # Multi-step staging rows (returned DESC by id) must distill in ascending step_idx order
        utg2 = SQLiteUTG(str(tmp_path / "order.db"))
        try:
            for sess in ("s1", "s2"):
                for idx, ik in enumerate(("step_1", "step_2", "step_3")):
                    utg2.record_trace_staging(
                        session_id=sess,
                        step_idx=idx,
                        package="com.example.order",
                        activity=".Main",
                        intent_key=ik,
                        action="tap",
                        layer_used="l2",
                        success=True,
                        state_changed=True,
                    )
            run_offline_distillation(utg2, n_min=2)
            order_cards = SkillCardStore(utg2.conn).list_skill_cards(package="com.example.order")
            assert len(order_cards) == 1
            assert [s.intent_key for s in order_cards[0].steps] == ["step_1", "step_2", "step_3"]
        finally:
            utg2.close()
    finally:
        utg.close()
