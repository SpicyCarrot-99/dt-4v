"""Track B Runner: Intent Shortcut -> L1 UTG/ROI Reflex -> L1.5 Local VLM -> L2 Cloud VLM."""
from __future__ import annotations

from collections import deque
import hashlib
import math
import time
import uuid
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from src.common import FlowLaunchError
from src.common.coords import NormBox, NormPoint
from src.common.imaging import (
    compute_grid_sig_384,
    compute_phash64,
    compute_static_mask_from_frames,
    hamming_distance,
)
from src.common.tracer import SessionTracer
from src.common.types import ActionSpec, ActionType, ExecutionStepResult, ForegroundApp
from src.guardrails.anti_oscillation import AntiOscillationGuard
from src.guardrails.safety import SafetyGuard
from src.l0_bus.interfaces import ProtocolBus, TouchBus, VideoSource
from src.shell.controller import ShellController
from src.shell.stats import classify_route_track
from src.track_b.distiller import sanitize_pii_text
from src.track_b.foreground_goal import matches, parse_expected
from src.track_b.l1_utg import LocalROIAnchorMatcher, SQLiteUTG, load_flow_yaml
from src.track_b.settle_detector import SettleDetector
from src.track_b.skill_cards import SkillCardStore, TAMProgress
from src.track_b.vlm_escalator import VLMEscalator

_COORD_ACTIONS = (ActionType.TAP, ActionType.LONG_PRESS)
_UTG_WRITEBACK_ACTIONS = (ActionType.TAP, ActionType.LONG_PRESS, ActionType.SWIPE)


class TrackBRunner:
    """Event-driven Track B scheduler with automatic UTG write-back on L1.5/L2/ROI recovery."""

    def __init__(
        self,
        video_source: VideoSource,
        touch_bus: TouchBus,
        protocol_bus: ProtocolBus,
        utg: SQLiteUTG,
        vlm: Optional[VLMEscalator] = None,
        settle_detector: Optional[SettleDetector] = None,
        roi_matcher: Optional[LocalROIAnchorMatcher] = None,
        safety_guard: Optional[SafetyGuard] = None,
        anti_oscillation: Optional[AntiOscillationGuard] = None,
        confirm_callback: Optional[Callable[[str], bool]] = None,
        humanize: bool = True,
        post_verify_timeout_s: float = 0.9,
        allow_mock_vlm: bool = True,
        shell: Optional[ShellController] = None,
        device_id: str = "default",
        enable_shell: bool = True,
        app_version_provider: Optional[Callable[[str], str]] = None,
        tracer: Optional[SessionTracer] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        strict_l1_gate: bool = False,
        enable_soft_priors: bool = True,
        stage_traces: bool = True,
    ) -> None:
        self.video = video_source
        self.touch = touch_bus
        self.proto = protocol_bus
        self.utg = utg
        self.vlm = vlm or VLMEscalator()
        self.settle = settle_detector or SettleDetector()
        self.roi_matcher = roi_matcher or LocalROIAnchorMatcher()
        self.safety = safety_guard or SafetyGuard()
        self.anti_osc = anti_oscillation or AntiOscillationGuard()
        self.confirm_callback = confirm_callback
        self.humanize = humanize
        self.post_verify_timeout_s = post_verify_timeout_s
        self.allow_mock_vlm = allow_mock_vlm
        self.device_id = device_id
        self.app_version_provider = app_version_provider
        self.tracer = tracer
        self._sleep_fn: Callable[[float], None] = sleep_fn if sleep_fn is not None else time.sleep
        self._step_counter = 0
        self.shell: Optional[ShellController] = (
            shell if shell is not None else (ShellController(conn=self.utg.conn) if enable_shell else None)
        )
        self.strict_l1_gate = bool(strict_l1_gate)
        self.enable_soft_priors = bool(enable_soft_priors)
        self.stage_traces = bool(stage_traces)
        self.skill_store = SkillCardStore(self.utg.conn)
        self._state_frame_samples: Dict[Tuple[str, str], Deque[np.ndarray]] = {}
        self.reset_session()

    def reset_session(self, goal: str = "") -> None:
        self._l1_session_locked: Set[int] = set()
        self._consecutive_stalls: int = 0
        self._recovery_reset_count: int = 0
        self._recent_failed_actions: List[str] = []
        self._session_uuid: str = uuid.uuid4().hex[:12]
        self._tam_progress = TAMProgress(goal=goal)

    @staticmethod
    def _goal_intent_key(goal: str, step_idx: int) -> str:
        digest = hashlib.blake2b(goal.strip().lower().encode("utf-8"), digest_size=6).hexdigest()
        return f"goal:{digest}:step_{step_idx}"

    def _wait_settled_frame(
        self,
        min_seq: int = 0,
        reset_detector: bool = True,
        timeout_s: float = 1.5,
    ) -> Tuple[np.ndarray, int]:
        if reset_detector:
            self.settle.reset()
        deadline = time.perf_counter() + timeout_s
        last_seq = min_seq
        latest_frame: Optional[np.ndarray] = None
        while time.perf_counter() < deadline:
            pkt = self.video.wait_for_frame(after_seq=last_seq, timeout=0.05)
            if pkt is not None:
                last_seq = pkt.seq
                latest_frame = pkt.frame
                res = self.settle.feed(pkt.frame, timestamp=pkt.timestamp)
                if res.settled and res.frame is not None:
                    return res.frame, pkt.seq
        if latest_frame is not None:
            return latest_frame, last_seq
        pkt = self.video.get_latest_frame()
        if pkt is None:
            raise RuntimeError("No video frame available from L0 VideoSource.")
        return pkt.frame, pkt.seq

    def _execute_action(self, spec: ActionSpec) -> None:
        act = spec.action
        if act == ActionType.TAP and spec.point is not None:
            self.touch.tap(spec.point, humanize=self.humanize)
        elif act == ActionType.LONG_PRESS and spec.point is not None:
            self.touch.long_press(spec.point, duration_ms=int(spec.duration_ms or 600), humanize=self.humanize)
        elif act == ActionType.SWIPE and spec.point is not None:
            end_pt = spec.end_point or NormPoint(spec.point.x, max(0.0, spec.point.y - 0.3))
            self.touch.swipe(
                spec.point, end_pt, duration_ms=int(spec.duration_ms or 250), humanize=self.humanize
            )
        elif act == ActionType.BACK:
            self.touch.press_back()
        elif act == ActionType.HOME:
            self.touch.press_home()
        elif act == ActionType.ENTER:
            self.touch.press_enter()
        elif act == ActionType.KEYEVENT:
            self.touch.press_key(int(spec.keycode))
        elif act == ActionType.INPUT:
            self.touch.inject_text(spec.text)

    def _l2_ready(self) -> bool:
        return bool(
            self.vlm.is_l2_configured
            or (self.allow_mock_vlm and getattr(self.vlm, "l2_backend", None) is not None)
        )

    def _select_action(
        self,
        frame: np.ndarray,
        fg: ForegroundApp,
        before_phash: int,
        intent_key: str,
        prompt: str,
        anchor_roi: Optional[NormBox],
        anchor_texts: Sequence[str],
        explicit_action: Optional[str],
        explicit_text: str,
        force_tier: Optional[str],
        extra_blacklisted: Optional[Sequence[NormPoint]] = None,
        shell_ctx: Optional[Any] = None,
        explicit_end_point: Optional[NormPoint] = None,
        explicit_duration_ms: int = 0,
        explicit_keycode: int = 0,
    ) -> Tuple[ActionSpec, str]:
        self._last_skip_l15 = False
        blacklisted = self.anti_osc.get_blacklisted_norm_points(before_phash)
        if extra_blacklisted:
            blacklisted = list(blacklisted) + list(extra_blacklisted)

        def _rule(action: ActionType, **kw: Any) -> Tuple[ActionSpec, str]:
            return ActionSpec(action=action, conf=1.0, source_layer="l1_rule", reason=prompt, **kw), "l1_rule"

        if force_tier is None:
            if explicit_action == "back":
                return _rule(ActionType.BACK)
            if explicit_action == "home":
                return _rule(ActionType.HOME)
            if explicit_action == "enter":
                return _rule(ActionType.ENTER)
            if explicit_action == "keyevent":
                return _rule(ActionType.KEYEVENT, keycode=max(0, int(explicit_keycode)))
            if explicit_action == "wait":
                return _rule(ActionType.WAIT, duration_ms=int(explicit_duration_ms) or 1000)
            if explicit_action == "input":
                return _rule(ActionType.INPUT, text=explicit_text)
            if explicit_action == "swipe":
                start_pt = anchor_roi.center if anchor_roi else NormPoint(0.5, 0.72)
                end_pt = explicit_end_point or NormPoint(start_pt.x, max(0.15, start_pt.y - 0.38))
                return _rule(
                    ActionType.SWIPE,
                    point=start_pt,
                    end_point=end_pt,
                    duration_ms=int(explicit_duration_ms) or 250,
                )

        # Layer 1a: UTG Reflex
        if force_tier is None:
            grid_sig = compute_grid_sig_384(frame)
            matched = self.utg.match_state_detailed(fg.package, fg.activity, before_phash, grid_sig_384=grid_sig)
            if matched is not None:
                state_id, d_masked, _ = matched
                if state_id not in self._l1_session_locked:
                    edge = self.utg.lookup_edge(state_id, intent_key)
                    if edge is not None and edge.norm_xy is not None:
                        l1_allowed = not (edge.edge_class == "PARAM_DYNAMIC" or edge.is_mse)
                        if l1_allowed and self.strict_l1_gate:
                            mech = getattr(self.utg, "last_match_mechanism", "masked_384")
                            if mech != "masked_384" or not math.isfinite(d_masked):
                                l1_allowed = False
                            else:
                                p_route = min(edge.wilson95_lcb, edge.beta_lcb90)
                                n_eff = edge.succ_decayed + edge.fail_decayed
                                l1_allowed = (
                                    classify_route_track(
                                        d_masked=d_masked,
                                        p_route=p_route,
                                        n_eff=n_eff,
                                        edge_class=edge.edge_class,
                                        is_mse=edge.is_mse,
                                        l1_locked=False,
                                    )
                                    == "L1_REFLEX"
                                )
                        ap = edge.action_params or {}
                        end_pt: Optional[NormPoint] = None
                        dur_ms = int(ap.get("duration_ms", 0) or 0)
                        kcode = int(ap.get("keycode", 0) or 0)
                        if l1_allowed and edge.action == "swipe":
                            ex, ey = ap.get("end_x"), ap.get("end_y")
                            if ex is None or ey is None or not (0.0 <= float(ex) <= 1.0 and 0.0 <= float(ey) <= 1.0):
                                l1_allowed = False
                            else:
                                end_pt = NormPoint(float(ex), float(ey))
                                dur_ms = dur_ms or 250
                        elif l1_allowed and edge.action == "keyevent" and kcode <= 0:
                            l1_allowed = False
                        if l1_allowed and not self.anti_osc.is_blacklisted(before_phash, edge.norm_xy):
                            pt = edge.norm_xy
                            if edge.anchor_roi is not None and (anchor_texts or edge.anchor_text):
                                targets = list(anchor_texts) if anchor_texts else [edge.anchor_text]
                                ocr_pt = self.roi_matcher.match_text_in_roi(frame, edge.anchor_roi, targets)
                                if ocr_pt is not None:
                                    pt = ocr_pt
                            return (
                                ActionSpec(
                                    action=ActionType(edge.action),
                                    point=pt,
                                    end_point=end_pt,
                                    duration_ms=dur_ms,
                                    keycode=kcode,
                                    conf=edge.confidence,
                                    source_layer="l1_utg",
                                    roi=edge.anchor_roi,
                                    meta={"utg_state_id": state_id},
                                ),
                                "l1_utg",
                            )

        # Layer 1b: Cold-start Local ROI OCR Anchor (never full-screen)
        if force_tier is None and anchor_roi is not None and anchor_texts:
            ocr_pt = self.roi_matcher.match_text_in_roi(frame, anchor_roi, list(anchor_texts))
            if ocr_pt is not None and not self.anti_osc.is_blacklisted(before_phash, ocr_pt):
                return (
                    ActionSpec(
                        action=ActionType.TAP,
                        point=ocr_pt,
                        conf=0.92,
                        source_layer="l1_roi_anchor",
                        roi=anchor_roi,
                        reason=prompt,
                    ),
                    "l1_roi_anchor",
                )

        # P_route: online tier routing may skip L1.5 straight to L2
        skip_l15 = False
        if force_tier is None and self._l2_ready() and self.shell is not None and shell_ctx is not None:
            skip_fn = getattr(self.shell, "should_skip_l15", None)
            if callable(skip_fn):
                skip_l15 = bool(skip_fn(shell_ctx))
        self._last_skip_l15 = skip_l15

        # Soft Priors + TAM Progress for VLM tiers
        soft_prior_text = ""
        matched_skill_ids: List[str] = []
        if self.enable_soft_priors:
            hints = self.skill_store.retrieve_step_hints(
                fg.package, fg.activity, f"{intent_key} {prompt}", max_hints=2, only_certified=True
            )
            matched_skill_ids = list(dict.fromkeys(h.skill_id for h in hints))
            parts = [h.format_text() for h in hints]
            tam_str = self._tam_progress.format_summary()
            if tam_str:
                parts.append(f"[TAM] {tam_str}")
            soft_prior_text = " ".join(parts)

        # Layer 1.5: Local VLM
        if not skip_l15 and force_tier in (None, "l15") and (self.allow_mock_vlm or self.vlm.is_l15_configured):
            rec_fn = getattr(self.shell, "record_tier_outcome", None) if self.shell is not None else None
            try:
                cand = self.vlm.ground(
                    prompt, frame, tier="l15", blacklisted_points=blacklisted, soft_prior_text=soft_prior_text
                )
                if matched_skill_ids:
                    cand.meta["matched_skill_ids"] = matched_skill_ids
                if cand.point is None or not self.anti_osc.is_blacklisted(before_phash, cand.point):
                    if cand.conf >= 0.70 or force_tier == "l15":
                        return cand, "l15"
            except Exception as exc:
                if force_tier == "l15" or (not self.allow_mock_vlm and not self.vlm.is_l2_configured):
                    raise RuntimeError(f"L1.5 VLM error: {exc}") from exc
            # L1.5 fell back to L2 (low conf / blacklisted / exception): learn it
            if force_tier is None and shell_ctx is not None and callable(rec_fn):
                rec_fn("l15", False, shell_ctx)

        # Layer 2: Cloud VLM Fallback
        if not self.allow_mock_vlm and not self.vlm.is_l2_configured:
            raise RuntimeError(
                "VLM not configured: copy .env.example to .env and set DT4V_L15_* or DT4V_L2_* "
                "(or pass --allow-mock-vlm for dry test)"
            )
        try:
            cand2 = self.vlm.ground(
                prompt, frame, tier="l2", blacklisted_points=blacklisted, soft_prior_text=soft_prior_text
            )
            if matched_skill_ids:
                cand2.meta["matched_skill_ids"] = matched_skill_ids
            return cand2, "l2"
        except Exception as exc:
            raise RuntimeError(f"L2 VLM error: {exc}") from exc

    def _emit_trace(
        self,
        *,
        intent_key: str,
        prompt: str,
        fg: Optional[ForegroundApp],
        app_ver: str,
        layer_used: str,
        spec: Optional[ActionSpec],
        raw_pt: Optional[NormPoint],
        tap_tr: Any,
        state_changed: bool,
        result: ExecutionStepResult,
        before_frame: Any,
        after_frame: Any,
    ) -> None:
        if self.tracer is None:
            return
        try:
            self.tracer.record_step(
                session_uuid=self._session_uuid,
                step_idx=self._step_counter,
                intent_key=intent_key,
                prompt=prompt,
                package=fg.package if fg else "",
                activity=fg.activity if fg else "",
                app_version=app_ver,
                layer_used=layer_used,
                action=spec.action.value if spec is not None else "",
                raw_xy=raw_pt,
                calibrated_xy=tap_tr.calibrated_point if tap_tr is not None else None,
                exec_xy=spec.point if spec is not None else None,
                grid_adjusted=bool(tap_tr.grid_adjusted) if tap_tr is not None else False,
                grid_weight=float(tap_tr.grid_weight) if tap_tr is not None else 1.0,
                state_changed=state_changed,
                success=result.success,
                escalated=result.escalated,
                blocked_reason=result.blocked_reason,
                latency_ms=result.latency_ms,
                shell_overhead_ms=result.shell_overhead_ms,
                before_frame=before_frame,
                after_frame=after_frame,
            )
        except Exception:
            return

    def run_step(
        self,
        intent_key: str,
        prompt: str,
        anchor_roi: Optional[NormBox] = None,
        anchor_text: str = "",
        anchor_texts: Optional[Sequence[str]] = None,
        explicit_action: Optional[str] = None,
        explicit_text: str = "",
        force_tier: Optional[str] = None,
        max_recovery_attempts: int = 1,
        explicit_end_point: Optional[NormPoint] = None,
        explicit_duration_ms: int = 0,
        explicit_keycode: int = 0,
        expected_foreground: Optional[ForegroundApp] = None,
    ) -> ExecutionStepResult:
        t0 = time.perf_counter()
        fresh_probe = getattr(self.proto, "get_foreground_app_fresh", None)
        if expected_foreground is not None and not callable(fresh_probe):
            return ExecutionStepResult(False, blocked_reason="FOREGROUND_PROBE_UNAVAILABLE", foreground_verified=False)
        texts = [t for t in (anchor_texts or ([anchor_text] if anchor_text else [])) if str(t).strip()]
        anchor_text_joined = "|".join(texts)

        frame, pre_seq = self._wait_settled_frame(min_seq=0, reset_detector=True)
        violation = self.safety.check_frame(frame)
        if violation is not None:
            res = ExecutionStepResult(success=False, blocked_reason=violation.reason)
            self._emit_trace(
                intent_key=intent_key, prompt=prompt, fg=None, app_ver="", layer_used="", spec=None,
                raw_pt=None, tap_tr=None, state_changed=False, result=res, before_frame=frame, after_frame=None,
            )
            return res

        fg: ForegroundApp = self.proto.get_foreground_app()
        before_phash = compute_phash64(frame)
        tier_override = force_tier
        escalated = False
        total_shell_ms = 0.0
        prev_failed_tap = None
        first_frame = frame
        app_ver = ""
        skip_l15_used = False

        for attempt in range(max_recovery_attempts + 1):
            app_ver = self.app_version_provider(fg.package) if self.app_version_provider else ""
            shell_ctx = None
            if self.shell is not None:
                shell_ctx = self.shell.prepare_step(frame, fg, device_id=self.device_id, app_version=app_ver)
                total_shell_ms += shell_ctx.overhead_ms

            try:
                spec, layer_used = self._select_action(
                    frame=frame,
                    fg=fg,
                    before_phash=before_phash,
                    intent_key=intent_key,
                    prompt=prompt,
                    anchor_roi=anchor_roi,
                    anchor_texts=texts,
                    explicit_action=explicit_action,
                    explicit_text=explicit_text,
                    force_tier=tier_override,
                    extra_blacklisted=shell_ctx.avoid_points if shell_ctx is not None else None,
                    shell_ctx=shell_ctx,
                    explicit_end_point=explicit_end_point,
                    explicit_duration_ms=explicit_duration_ms,
                    explicit_keycode=explicit_keycode,
                )
                skip_l15_used = bool(getattr(self, "_last_skip_l15", False))
            except Exception as exc:
                res = ExecutionStepResult(
                    success=False,
                    before_phash=before_phash,
                    blocked_reason=str(exc),
                    shell_overhead_ms=total_shell_ms,
                )
                self._emit_trace(
                    intent_key=intent_key, prompt=prompt, fg=fg, app_ver=app_ver, layer_used="", spec=None,
                    raw_pt=None, tap_tr=None, state_changed=False, result=res,
                    before_frame=first_frame, after_frame=None,
                )
                return res

            # Flow YAML `long_press` over a grounded tap: promote the gesture
            if (
                explicit_action == "long_press"
                and spec.action == ActionType.TAP
                and spec.point is not None
            ):
                spec.action = ActionType.LONG_PRESS
                spec.duration_ms = int(explicit_duration_ms) or 600

            def _tier_rec(success: bool) -> float:
                if layer_used in ("l15", "l2") and self.shell is not None and shell_ctx is not None:
                    fn = getattr(self.shell, "record_tier_outcome", None)
                    if callable(fn):
                        return float(fn(layer_used, success, shell_ctx) or 0.0)
                return 0.0

            def checked_foreground(end_frame, *, fresh_frame: bool, end_hash: int) -> ExecutionStepResult:
                # Narrow postcondition only: do not update action/tier confidence merely
                # because an activity is visible (it might already have been visible).
                reason = ""
                if not fresh_frame:
                    reason = "POSTCONDITION_FRAME_UNAVAILABLE"
                else:
                    guard = self.safety.check_frame(end_frame)
                    if guard is not None:
                        reason = guard.reason
                    else:
                        try:
                            seen = fresh_probe()
                        except Exception:
                            seen = None
                        if not isinstance(seen, ForegroundApp) or not seen.activity or seen.package in ("", "unknown"):
                            reason = "FOREGROUND_PROBE_UNAVAILABLE"
                        elif self.safety.is_red_zone_package(seen):
                            reason = "POSTCONDITION_SENSITIVE_FOREGROUND"
                        elif not matches(expected_foreground, seen):
                            reason = "FOREGROUND_TARGET_NOT_OBSERVED"
                result = ExecutionStepResult(
                    success=not reason, foreground_verified=not reason, action_spec=spec,
                    before_phash=before_phash, after_phash=end_hash,
                    latency_ms=(time.perf_counter() - t0) * 1000.0, layer_used=layer_used,
                    blocked_reason=reason, shell_overhead_ms=total_shell_ms,
                )
                self._emit_trace(
                    intent_key=intent_key, prompt=prompt, fg=fg, app_ver=app_ver, layer_used=layer_used,
                    spec=spec, raw_pt=spec.point, tap_tr=None,
                    state_changed=hamming_distance(before_phash, end_hash) > 4, result=result,
                    before_frame=first_frame, after_frame=None,  # Do not persist post-action frames in this path.
                )
                self._step_counter += 1
                return result

            # DONE alone is a legacy completion signal, not evidence for an explicit target.
            if spec.action == ActionType.DONE:
                if expected_foreground is not None:
                    return checked_foreground(frame, fresh_frame=True, end_hash=before_phash)
                total_shell_ms += _tier_rec(True)
                res = ExecutionStepResult(
                    success=True,
                    action_spec=spec,
                    before_phash=before_phash,
                    after_phash=before_phash,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    layer_used=layer_used,
                    escalated=escalated,
                    shell_overhead_ms=total_shell_ms,
                )
                self._emit_trace(
                    intent_key=intent_key, prompt=prompt, fg=fg, app_ver=app_ver, layer_used=layer_used,
                    spec=spec, raw_pt=spec.point, tap_tr=None, state_changed=False, result=res,
                    before_frame=first_frame, after_frame=None,
                )
                return res

            if spec.action == ActionType.WAIT:
                wait_s = min(10.0, max(0.05, (spec.duration_ms or 1000) / 1000.0))
                self._sleep_fn(wait_s)
                old_seq = pre_seq
                after_frame, pre_seq = self._wait_settled_frame(
                    min_seq=pre_seq, reset_detector=True, timeout_s=self.post_verify_timeout_s
                )
                after_phash = compute_phash64(after_frame)
                if expected_foreground is not None:
                    return checked_foreground(after_frame, fresh_frame=pre_seq > old_seq, end_hash=after_phash)
                self.vlm.record_outcome("waited")
                total_shell_ms += _tier_rec(True)
                res = ExecutionStepResult(
                    success=True,
                    action_spec=spec,
                    before_phash=before_phash,
                    after_phash=after_phash,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    layer_used=layer_used,
                    escalated=escalated,
                    shell_overhead_ms=total_shell_ms,
                )
                self._emit_trace(
                    intent_key=intent_key, prompt=prompt, fg=fg, app_ver=app_ver, layer_used=layer_used,
                    spec=spec, raw_pt=None, tap_tr=None, state_changed=False, result=res,
                    before_frame=first_frame, after_frame=after_frame,
                )
                return res

            raw_pt = spec.point
            tap_tr = None
            if (
                self.shell is not None
                and shell_ctx is not None
                and spec.action in _COORD_ACTIONS
                and spec.point is not None
            ):
                tap_tr = self.shell.transform_tap(spec.point, layer_used, shell_ctx)
                spec.point = tap_tr.exec_point
                total_shell_ms += tap_tr.overhead_ms

            allowed, act_violation = self.safety.check_action(
                fg,
                action_desc=f"{intent_key} {prompt}",
                ocr_text=anchor_text_joined,
                confirm_callback=self.confirm_callback,
            )
            if not allowed and act_violation is not None:
                res = ExecutionStepResult(
                    success=False,
                    action_spec=spec,
                    before_phash=before_phash,
                    layer_used=layer_used,
                    blocked_reason=act_violation.reason,
                )
                self._emit_trace(
                    intent_key=intent_key, prompt=prompt, fg=fg, app_ver=app_ver, layer_used=layer_used,
                    spec=spec, raw_pt=raw_pt, tap_tr=tap_tr, state_changed=False, result=res,
                    before_frame=first_frame, after_frame=None,
                )
                return res

            self._execute_action(spec)
            old_seq = pre_seq

            # Post-action verification: wait strictly for a newer frame (seq > pre_seq)
            after_frame, pre_seq = self._wait_settled_frame(
                min_seq=pre_seq,
                reset_detector=True,
                timeout_s=self.post_verify_timeout_s,
            )
            after_phash = compute_phash64(after_frame)
            if expected_foreground is not None:
                return checked_foreground(after_frame, fresh_frame=pre_seq > old_seq, end_hash=after_phash)
            after_fg = self.proto.get_foreground_app()
            state_changed = (hamming_distance(before_phash, after_phash) > 4) or (after_fg != fg)

            alert = None
            if spec.point is not None:
                alert = self.anti_osc.record(
                    before_phash,
                    after_phash,
                    spec.point,
                    is_recovery=(layer_used in ("l15", "l2")),
                )
            self.vlm.record_outcome(
                f"changed={state_changed},pkg={after_fg.package}" + (f",alert={alert.code}" if alert else "")
            )

            if (
                self.shell is not None
                and shell_ctx is not None
                and spec.action in _COORD_ACTIONS
                and spec.point is not None
            ):
                _, post_ms = self.shell.record_step_outcome(
                    spec.point,
                    success=state_changed,
                    ctx=shell_ctx,
                    prev_failed_attempt=prev_failed_tap if state_changed else None,
                    alert_present=(alert is not None),
                )
                total_shell_ms += post_ms
                if not state_changed and raw_pt is not None:
                    prev_failed_tap = {
                        "raw_point": raw_pt,
                        "layer": layer_used,
                        "package": fg.package,
                        "orientation_bucket": shell_ctx.orientation_bucket,
                        "grid_adjusted": tap_tr.grid_adjusted if tap_tr is not None else False,
                    }

            # UTG consecutive-failure demotion bookkeeping & session lockout
            utg_sid = spec.meta.get("utg_state_id") if spec.meta else None
            if layer_used == "l1_utg" and utg_sid is not None:
                if state_changed:
                    self.utg.record_edge_success(int(utg_sid), intent_key)
                else:
                    self.utg.record_edge_failure(int(utg_sid), intent_key)
                    self._l1_session_locked.add(int(utg_sid))

            # Soft Prior falsification bookkeeping (deduplicated per observation)
            if spec.meta and spec.meta.get("hint_applicable") is False:
                obs_id = f"{self._session_uuid}:{self._step_counter}:{attempt}"
                for sid in dict.fromkeys(str(s) for s in (spec.meta.get("matched_skill_ids") or [])):
                    self.skill_store.record_falsification(sid, observation_id=obs_id)

            # P_route online tier outcome learning
            total_shell_ms += _tier_rec(state_changed)

            # Stage PII-scrubbed trace for offline distillation
            if self.stage_traces and hasattr(self.utg, "record_trace_staging"):
                try:
                    self.utg.record_trace_staging(
                        session_id=self._session_uuid,
                        step_idx=self._step_counter,
                        package=fg.package,
                        activity=fg.activity,
                        intent_key=sanitize_pii_text(intent_key),
                        action=spec.action.value,
                        layer_used=layer_used,
                        success=state_changed,
                        state_changed=state_changed,
                        params={"prompt": sanitize_pii_text(prompt), "text": sanitize_pii_text(spec.text)},
                    )
                    self._step_counter += 1
                except Exception:
                    pass

            # TAM progress & sparse context reset on consecutive stalls / oscillation
            if state_changed:
                self._consecutive_stalls = 0
                self._tam_progress.completed_steps.append(intent_key)
                self._tam_progress.current_step += 1
            else:
                self._consecutive_stalls += 1
                fail_tag = f"{intent_key}:{spec.action.value}"
                self._recent_failed_actions.append(fail_tag)
                self._tam_progress.failed_actions.append(fail_tag)
                if self._consecutive_stalls >= 2 or (alert is not None and alert.code == "OSCILLATION_ABA"):
                    if self._recovery_reset_count >= 3:
                        res = ExecutionStepResult(
                            success=False,
                            action_spec=spec,
                            before_phash=before_phash,
                            after_phash=after_phash,
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                            layer_used=layer_used,
                            escalated=True,
                            blocked_reason="MAX_RECOVERY_RESETS_EXCEEDED",
                            shell_overhead_ms=total_shell_ms,
                        )
                        self._emit_trace(
                            intent_key=intent_key, prompt=prompt, fg=fg, app_ver=app_ver, layer_used=layer_used,
                            spec=spec, raw_pt=raw_pt, tap_tr=tap_tr, state_changed=state_changed, result=res,
                            before_frame=first_frame, after_frame=after_frame,
                        )
                        return res
                    self._recovery_reset_count += 1
                    self.vlm.sparse_context_reset(self._tam_progress.format_summary(), self._recent_failed_actions)
                    self._consecutive_stalls = 0

            # Write back new UTG state & edge on verified success (with real 384-bit sig & multi-frame static mask)
            if (
                state_changed
                and layer_used in ("l1_roi_anchor", "l15", "l2")
                and spec.action in _UTG_WRITEBACK_ACTIONS
                and spec.point is not None
            ):
                before_sig = compute_grid_sig_384(first_frame)
                after_sig = compute_grid_sig_384(after_frame)
                s_key = (fg.package, fg.activity)
                sample_buf = self._state_frame_samples.setdefault(s_key, deque(maxlen=4))
                sample_buf.append(cv2.resize(first_frame, (160, 120), interpolation=cv2.INTER_AREA))
                mask_static: Optional[bytes] = None
                wgrid_q: Optional[bytes] = None
                if len(sample_buf) >= 2:
                    mask_static, wgrid_q = compute_static_mask_from_frames(list(sample_buf))
                src_id = self.utg.upsert_state(
                    fg.package,
                    fg.activity,
                    before_phash,
                    grid_sig_384=before_sig,
                    mask_static_384=mask_static,
                    wgrid_quant=wgrid_q,
                )
                dst_id = self.utg.upsert_state(
                    after_fg.package,
                    after_fg.activity,
                    after_phash,
                    grid_sig_384=after_sig,
                )
                action_params: Dict[str, Any] = {}
                if spec.action == ActionType.SWIPE and spec.end_point is not None:
                    action_params = {
                        "end_x": float(spec.end_point.x),
                        "end_y": float(spec.end_point.y),
                        "duration_ms": int(spec.duration_ms or 250),
                    }
                elif spec.action == ActionType.KEYEVENT and spec.keycode > 0:
                    action_params = {"keycode": int(spec.keycode)}
                is_param = (sanitize_pii_text(intent_key) != intent_key) or (sanitize_pii_text(prompt) != prompt)
                edge_cls = "PARAM_DYNAMIC" if is_param else "STATIC_NAV"
                is_mse_edge = spec.action in (ActionType.INPUT, ActionType.KEYEVENT)
                self.utg.upsert_edge(
                    src_state_id=src_id,
                    intent_key=intent_key,
                    action=spec.action.value,
                    norm_xy=spec.point,
                    anchor_roi=anchor_roi,
                    anchor_text=anchor_text_joined,
                    dst_state_id=dst_id,
                    confidence=spec.conf,
                    edge_class=edge_cls,
                    is_mse=is_mse_edge,
                    action_params=action_params or None,
                )

            if state_changed or attempt >= max_recovery_attempts:
                res = ExecutionStepResult(
                    success=state_changed,
                    action_spec=spec,
                    before_phash=before_phash,
                    after_phash=after_phash,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    layer_used=layer_used,
                    escalated=escalated or (alert is not None),
                    shell_overhead_ms=total_shell_ms,
                )
                self._emit_trace(
                    intent_key=intent_key, prompt=prompt, fg=fg, app_ver=app_ver, layer_used=layer_used,
                    spec=spec, raw_pt=raw_pt, tap_tr=tap_tr, state_changed=state_changed, result=res,
                    before_frame=first_frame, after_frame=after_frame,
                )
                return res

            # Auto-escalate on no-change / oscillation
            escalated = True
            frame = after_frame
            fg = after_fg
            before_phash = after_phash
            if layer_used in ("l15", "l2"):
                tier_override = "l2"
            elif force_tier is None and self._l2_ready() and skip_l15_used:
                tier_override = "l2"
            else:
                tier_override = "l15"

        res = ExecutionStepResult(success=False, latency_ms=(time.perf_counter() - t0) * 1000.0)
        self._emit_trace(
            intent_key=intent_key, prompt=prompt, fg=fg, app_ver=app_ver, layer_used="", spec=None,
            raw_pt=None, tap_tr=None, state_changed=False, result=res, before_frame=first_frame, after_frame=None,
        )
        return res

    @staticmethod
    def _parse_end_point(raw: Any) -> Optional[NormPoint]:
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            return None
        try:
            x, y = float(raw[0]), float(raw[1])
        except (TypeError, ValueError):
            return None
        if max(x, y) > 1.0:  # grid1000 coordinates
            x, y = x / 1000.0, y / 1000.0
        return NormPoint(min(1.0, max(0.0, x)), min(1.0, max(0.0, y)))

    def run_flow(self, yaml_path: str) -> List[ExecutionStepResult]:
        self.reset_session(goal=yaml_path)
        flow = load_flow_yaml(yaml_path)
        steps = flow.get("steps", [])
        try:
            goals = [parse_expected(s["expected_foreground"]) if "expected_foreground" in s else None for s in steps]
        except ValueError as exc:
            # Validate the full list before launching an intent or injecting any action.
            return [ExecutionStepResult(False, blocked_reason=str(exc), foreground_verified=False)]
        if any(goals) and not callable(getattr(self.proto, "get_foreground_app_fresh", None)):
            return [ExecutionStepResult(False, blocked_reason="FOREGROUND_PROBE_UNAVAILABLE", foreground_verified=False)]
        intent_uri = str(flow.get("intent", "")).strip()
        if intent_uri:
            # A failed launch leaves the *previous* app on screen. Do not ground
            # even one step there, or let batch modes count it as a finished flow.
            try:
                acknowledged = self.proto.launch_intent(intent_uri)
            except Exception as exc:
                raise FlowLaunchError("FLOW_INTENT_NOT_ACKNOWLEDGED") from exc
            if acknowledged is not True:
                raise FlowLaunchError("FLOW_INTENT_NOT_ACKNOWLEDGED")

        results: List[ExecutionStepResult] = []
        for i, step in enumerate(steps):
            roi_raw = step.get("roi")
            roi = NormBox(*roi_raw) if roi_raw else None
            try:
                duration_ms = max(0, int(step.get("duration_ms", 0) or 0))
                keycode = max(0, int(step.get("keycode", 0) or 0))
            except (TypeError, ValueError):
                duration_ms, keycode = 0, 0
            res = self.run_step(
                intent_key=str(step.get("id", step.get("prompt", "step"))),
                prompt=str(step.get("prompt", "")),
                anchor_roi=roi,
                anchor_text=str(step.get("anchor_text", "")),
                anchor_texts=step.get("anchor_texts"),
                explicit_action=step.get("action"),
                explicit_text=str(step.get("text", "")),
                explicit_end_point=self._parse_end_point(step.get("end_point")),
                explicit_duration_ms=duration_ms,
                explicit_keycode=keycode,
                **({"expected_foreground": goals[i]} if goals[i] is not None else {}),
            )
            if res.blocked_reason and res.foreground_verified is None and any(goals[i:]):
                res.foreground_verified = False  # A required target could not be checked.
            results.append(res)
            if res.blocked_reason:
                break
        return results

    def run_goal(self, goal: str, max_steps: int = 5) -> List[ExecutionStepResult]:
        """Execute a free-form natural language goal step-by-step until done or max_steps."""
        self.reset_session(goal=goal)
        results: List[ExecutionStepResult] = []
        total = max(1, max_steps)
        for idx in range(total):
            step_prompt = f"[Step {idx + 1}/{total}] {goal}"
            res = self.run_step(intent_key=self._goal_intent_key(goal, idx + 1), prompt=step_prompt)
            results.append(res)
            if res.blocked_reason:
                break
            if res.action_spec and res.action_spec.action == ActionType.DONE:
                break
        return results
