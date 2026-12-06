"""Track A generic declarative pixel policy engine (priority, state, edge-trigger, multi-action)."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from src.common.coords import NormBox, NormPoint, backproject_local_to_global, crop_image_by_norm_box
from src.track_a.realtime_loop import OpenCVTemplateDetector, YoloV11OnnxDetector


_VALID_ACTIONS = ("tap", "swipe", "long_press", "back", "stop")


def _validate_norm_box(vals: Any, field_name: str) -> NormBox:
    if not isinstance(vals, (list, tuple)) or len(vals) != 4:
        raise ValueError(f"{field_name} must be [x1, y1, x2, y2], got {vals!r}")
    x1, y1, x2, y2 = (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"{field_name} must satisfy 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0, got {vals!r}")
    return NormBox(x1, y1, x2, y2)


def _validate_norm_point(vals: Any, field_name: str) -> NormPoint:
    if not isinstance(vals, (list, tuple)) or len(vals) != 2:
        raise ValueError(f"{field_name} must be [x, y], got {vals!r}")
    x, y = float(vals[0]), float(vals[1])
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f"{field_name} coordinates must be in [0.0, 1.0], got {vals!r}")
    return NormPoint(x, y)


def _validate_hsv_bound(bound: Any, field_name: str) -> Tuple[int, int, int]:
    if not isinstance(bound, (list, tuple)) or len(bound) != 3:
        raise ValueError(f"{field_name} must be [H, S, V], got {bound!r}")
    h, s, v = int(bound[0]), int(bound[1]), int(bound[2])
    if not (0 <= h <= 179 and 0 <= s <= 255 and 0 <= v <= 255):
        raise ValueError(f"{field_name} out of OpenCV HSV range (H:0..179, S:0..255, V:0..255): {bound!r}")
    return (h, s, v)


@dataclass
class PixelCondition:
    """Generic visual condition: template matching, YOLOv11 class, or HSV color ratio."""

    kind: str  # "template" | "yolo" | "color_hsv"
    template_detector: Optional[OpenCVTemplateDetector] = None
    yolo_detector: Optional[YoloV11OnnxDetector] = None
    target_class: Optional[int] = None
    conf_threshold: float = 0.45
    hsv_ranges: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = field(default_factory=list)
    min_ratio: float = 0.05


@dataclass(frozen=True)
class SubCondition:
    roi: NormBox
    condition: PixelCondition


@dataclass
class TrackARule:
    """Single prioritized rule inside a Track A policy."""

    id: str
    priority: int
    roi: NormBox
    match: PixelCondition
    action: str = "tap"  # tap | swipe | long_press | back | stop
    end_point: Optional[NormPoint] = None
    duration_ms: int = 250
    require_present: Optional[SubCondition] = None
    require_absent: Optional[SubCondition] = None
    cooldown_s: float = 0.35
    stable_frames: int = 1
    edge_trigger: bool = False
    max_triggers: Optional[int] = None
    stop_after_trigger: bool = False

    # Mutable per-run state
    trigger_count: int = 0
    stable_count: int = 0
    edge_locked: bool = False
    last_trigger_ts: Optional[float] = None


@dataclass(frozen=True)
class PolicyDecision:
    rule_id: str
    action: str
    point: Optional[NormPoint] = None
    end_point: Optional[NormPoint] = None
    duration_ms: int = 250
    score: float = 1.0
    stop_after_trigger: bool = False


class TrackAPolicy:
    """Prioritized state-aware Track A pixel policy engine."""

    def __init__(self, rules: List[TrackARule], name: str = "track_a_policy") -> None:
        self.name = name
        self.rules: List[TrackARule] = sorted(rules, key=lambda r: r.priority, reverse=True)
        self._last_trigger_ts: Optional[float] = None
        self.stop_requested: bool = False
        self.stop_reason: str = ""

    def reset(self) -> None:
        """Reset all mutable counters and edge-trigger locks (called on run start & Track B->A switch)."""
        self._last_trigger_ts = None
        self.stop_requested = False
        self.stop_reason = ""
        for rule in self.rules:
            rule.trigger_count = 0
            rule.stable_count = 0
            rule.edge_locked = False
            rule.last_trigger_ts = None

    @staticmethod
    def _eval_condition(
        frame: np.ndarray,
        roi: NormBox,
        cond: PixelCondition,
        yolo_cache: Dict[Tuple[int, NormBox], Optional[np.ndarray]],
    ) -> Tuple[bool, Optional[NormPoint], float]:
        roi_bgr, actual_roi = crop_image_by_norm_box(frame, roi)
        if roi_bgr.size == 0:
            return False, None, 0.0

        if cond.kind == "template":
            if cond.template_detector is None:
                return False, None, 0.0
            hit = cond.template_detector.detect(roi_bgr, actual_roi)
            if hit is None:
                return False, None, 0.0
            return True, hit.point, hit.score

        if cond.kind == "yolo":
            if cond.yolo_detector is None:
                return False, None, 0.0
            cache_key = (id(cond.yolo_detector), actual_roi)
            if cache_key not in yolo_cache:
                yolo_cache[cache_key] = cond.yolo_detector.infer_preds(roi_bgr)
            preds = yolo_cache[cache_key]
            if preds is None:
                return False, None, 0.0
            hit = cond.yolo_detector.select_hit(
                preds,
                actual_roi,
                target_class=cond.target_class,
                conf_threshold=cond.conf_threshold,
            )
            if hit is None:
                return False, None, 0.0
            return True, hit.point, hit.score

        if cond.kind == "color_hsv":
            if not cond.hsv_ranges:
                return False, None, 0.0
            hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
            mask: Optional[np.ndarray] = None
            for low, high in cond.hsv_ranges:
                part = cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))
                mask = part if mask is None else cv2.bitwise_or(mask, part)
            if mask is None:
                return False, None, 0.0
            nz = int(cv2.countNonZero(mask))
            ratio = float(nz) / float(mask.shape[0] * mask.shape[1])
            if ratio < cond.min_ratio or nz == 0:
                return False, None, ratio
            ys, xs = np.nonzero(mask)
            cx = float(np.mean(xs)) / float(mask.shape[1])
            cy = float(np.mean(ys)) / float(mask.shape[0])
            pt = backproject_local_to_global(NormPoint(cx, cy), actual_roi)
            return True, pt, ratio

        return False, None, 0.0

    def evaluate(
        self,
        frame: np.ndarray,
        now: float,
        global_cooldown_s: float = 0.0,
    ) -> Optional[PolicyDecision]:
        """Evaluate rules by priority; maintain edge-trigger & debounce states without deadlocks."""
        yolo_cache: Dict[Tuple[int, NormBox], Optional[np.ndarray]] = {}
        selected: Optional[PolicyDecision] = None

        for rule in self.rules:
            if rule.max_triggers is not None and rule.trigger_count >= rule.max_triggers:
                continue

            if selected is not None:
                # Keep unlocking edge_trigger and clearing stale debounce on lower-priority rules
                if (rule.edge_trigger and rule.edge_locked) or rule.stable_count > 0:
                    still_present, _, _ = self._eval_condition(frame, rule.roi, rule.match, yolo_cache)
                    if not still_present:
                        rule.edge_locked = False
                        rule.stable_count = 0
                continue

            matched, hit_pt, score = self._eval_condition(frame, rule.roi, rule.match, yolo_cache)
            if not matched:
                rule.edge_locked = False
                rule.stable_count = 0
                continue

            present_ok = True
            if rule.require_present is not None:
                present_ok, _, _ = self._eval_condition(
                    frame, rule.require_present.roi, rule.require_present.condition, yolo_cache
                )

            absent_ok = True
            if rule.require_absent is not None:
                found_forbidden, _, _ = self._eval_condition(
                    frame, rule.require_absent.roi, rule.require_absent.condition, yolo_cache
                )
                absent_ok = not found_forbidden

            if not (present_ok and absent_ok):
                rule.stable_count = 0
                continue

            rule.stable_count += 1

            rule_cd_ok = rule.last_trigger_ts is None or (now - rule.last_trigger_ts) >= rule.cooldown_s
            global_cd_ok = (
                global_cooldown_s <= 0.0
                or self._last_trigger_ts is None
                or (now - self._last_trigger_ts) >= global_cooldown_s
            )
            if rule.edge_locked or rule.stable_count < max(1, rule.stable_frames) or not (rule_cd_ok and global_cd_ok):
                continue

            rule.trigger_count += 1
            rule.last_trigger_ts = now
            self._last_trigger_ts = now
            if rule.edge_trigger:
                rule.edge_locked = True
            if rule.action == "stop" or rule.stop_after_trigger:
                self.stop_requested = True
                self.stop_reason = f"rule:{rule.id}"

            selected = PolicyDecision(
                rule_id=rule.id,
                action=rule.action,
                point=hit_pt or rule.roi.center,
                end_point=rule.end_point,
                duration_ms=rule.duration_ms,
                score=score,
                stop_after_trigger=(rule.action == "stop" or rule.stop_after_trigger),
            )

        return selected


def _parse_condition(
    raw: Dict[str, Any],
    base_dir: str,
    shared_yolo: Optional[YoloV11OnnxDetector],
    field_name: str,
) -> PixelCondition:
    if not isinstance(raw, dict):
        raise ValueError(f"{field_name} must be a mapping")
    kind = str(raw.get("type", "template")).strip().lower()

    if kind == "template":
        tmpl_rel = str(raw.get("template", "")).strip()
        if not tmpl_rel:
            raise ValueError(f"{field_name}.template path is required")
        cand_local = os.path.join(base_dir, tmpl_rel)
        tmpl_path = cand_local if os.path.isfile(cand_local) else tmpl_rel
        tmpl = cv2.imread(tmpl_path)
        if tmpl is None:
            raise FileNotFoundError(f"Template image not found for {field_name}: {tmpl_rel}")
        threshold = float(raw.get("threshold", 0.85))
        return PixelCondition(
            kind="template",
            template_detector=OpenCVTemplateDetector(tmpl, threshold=threshold, label=field_name),
        )

    if kind == "yolo":
        if shared_yolo is None:
            raise ValueError(f"{field_name} uses type=yolo, but top-level onnx_model is not set")
        t_cls = raw.get("target_class")
        return PixelCondition(
            kind="yolo",
            yolo_detector=shared_yolo,
            target_class=int(t_cls) if t_cls is not None else None,
            conf_threshold=float(raw.get("conf", 0.45)),
        )

    if kind == "color_hsv":
        ranges: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
        if "hsv_ranges" in raw and isinstance(raw["hsv_ranges"], list):
            for idx, item in enumerate(raw["hsv_ranges"]):
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise ValueError(f"{field_name}.hsv_ranges[{idx}] must be [lower, upper]")
                low = _validate_hsv_bound(item[0], f"{field_name}.hsv_ranges[{idx}][0]")
                high = _validate_hsv_bound(item[1], f"{field_name}.hsv_ranges[{idx}][1]")
                ranges.append((low, high))
        elif "hsv_lower" in raw and "hsv_upper" in raw:
            low = _validate_hsv_bound(raw["hsv_lower"], f"{field_name}.hsv_lower")
            high = _validate_hsv_bound(raw["hsv_upper"], f"{field_name}.hsv_upper")
            ranges.append((low, high))
        else:
            raise ValueError(f"{field_name} (color_hsv) requires hsv_ranges or hsv_lower/hsv_upper")
        min_ratio = float(raw.get("min_ratio", 0.05))
        return PixelCondition(kind="color_hsv", hsv_ranges=ranges, min_ratio=min_ratio)

    raise ValueError(f"Unsupported condition type in {field_name}: {kind!r}")


def load_track_a_policy(yaml_path: str) -> TrackAPolicy:
    """Load and strictly validate a declarative Track A YAML policy."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    base_dir = os.path.dirname(os.path.abspath(yaml_path))
    onnx_model_rel = str(data.get("onnx_model", "")).strip()
    shared_yolo: Optional[YoloV11OnnxDetector] = None
    if onnx_model_rel:
        cand = os.path.join(base_dir, onnx_model_rel)
        model_path = cand if os.path.isfile(cand) else onnx_model_rel
        shared_yolo = YoloV11OnnxDetector(model_path)

    raw_rules = data.get("rules", [])
    if not isinstance(raw_rules, list) or not raw_rules:
        raise ValueError("Track A policy YAML must define a non-empty 'rules' list")

    rules: List[TrackARule] = []
    for idx, item in enumerate(raw_rules):
        rid = str(item.get("id", f"rule_{idx}")).strip() or f"rule_{idx}"
        priority = int(item.get("priority", 0))
        roi = _validate_norm_box(item.get("roi", [0.0, 0.0, 1.0, 1.0]), f"rules[{rid}].roi")
        match_cond = _parse_condition(item.get("match", {}), base_dir, shared_yolo, f"rules[{rid}].match")

        action = str(item.get("action", "tap")).strip().lower()
        if action not in _VALID_ACTIONS:
            raise ValueError(f"rules[{rid}].action must be one of {_VALID_ACTIONS}, got {action!r}")

        end_pt: Optional[NormPoint] = None
        if action == "swipe":
            if "end_point" not in item:
                raise ValueError(f"rules[{rid}] with action='swipe' requires 'end_point'")
            end_pt = _validate_norm_point(item["end_point"], f"rules[{rid}].end_point")

        default_dur = 600 if action == "long_press" else 250
        duration_ms = int(item.get("duration_ms", default_dur))
        if duration_ms <= 0:
            raise ValueError(f"rules[{rid}].duration_ms must be > 0, got {duration_ms}")
        duration_ms = max(50, duration_ms)

        req_present: Optional[SubCondition] = None
        if isinstance(item.get("require_present"), dict):
            rp = item["require_present"]
            rp_roi = _validate_norm_box(rp.get("roi", [0.0, 0.0, 1.0, 1.0]), f"rules[{rid}].require_present.roi")
            rp_cond = _parse_condition(rp.get("match", rp), base_dir, shared_yolo, f"rules[{rid}].require_present")
            req_present = SubCondition(roi=rp_roi, condition=rp_cond)

        req_absent: Optional[SubCondition] = None
        if isinstance(item.get("require_absent"), dict):
            ra = item["require_absent"]
            ra_roi = _validate_norm_box(ra.get("roi", [0.0, 0.0, 1.0, 1.0]), f"rules[{rid}].require_absent.roi")
            ra_cond = _parse_condition(ra.get("match", ra), base_dir, shared_yolo, f"rules[{rid}].require_absent")
            req_absent = SubCondition(roi=ra_roi, condition=ra_cond)

        max_trig_raw = item.get("max_triggers")
        rules.append(
            TrackARule(
                id=rid,
                priority=priority,
                roi=roi,
                match=match_cond,
                action=action,
                end_point=end_pt,
                duration_ms=duration_ms,
                require_present=req_present,
                require_absent=req_absent,
                cooldown_s=float(item.get("cooldown_s", 0.35)),
                stable_frames=int(item.get("stable_frames", 1)),
                edge_trigger=bool(item.get("edge_trigger", False)),
                max_triggers=int(max_trig_raw) if max_trig_raw is not None else None,
                stop_after_trigger=bool(item.get("stop_after_trigger", False)),
            )
        )

    return TrackAPolicy(rules=rules, name=str(data.get("name", "track_a_policy")))
