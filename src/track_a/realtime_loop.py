"""Track A: 20-30Hz real-time pixel loop (ROI crop + OpenCV template / YOLOv11n ONNX)."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Protocol, Tuple

import cv2
import numpy as np

from src.common.coords import NormBox, NormPoint, backproject_local_to_global, crop_image_by_norm_box
from src.guardrails.safety import SafetyGuard
from src.l0_bus.interfaces import TouchBus, VideoSource

if TYPE_CHECKING:
    from src.track_a.policy import TrackAPolicy


@dataclass(frozen=True)
class DetectionHit:
    point: NormPoint
    score: float
    label: str = "target"


class PixelDetector(Protocol):
    def detect(self, roi_bgr: np.ndarray, actual_roi: NormBox) -> Optional[DetectionHit]:
        ...


class OpenCVTemplateDetector:
    """Fast template matching inside static normalized ROI."""

    def __init__(self, template_bgr: np.ndarray, threshold: float = 0.85, label: str = "template") -> None:
        self.template = template_bgr
        self.threshold = threshold
        self.label = label
        self.th, self.tw = template_bgr.shape[:2]

    def detect(self, roi_bgr: np.ndarray, actual_roi: NormBox) -> Optional[DetectionHit]:
        rh, rw = roi_bgr.shape[:2]
        if rh < self.th or rw < self.tw:
            return None
        res = cv2.matchTemplate(roi_bgr, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) < self.threshold:
            return None
        cx = max_loc[0] + self.tw * 0.5
        cy = max_loc[1] + self.th * 0.5
        local_pt = NormPoint(cx / float(rw), cy / float(rh))
        global_pt = backproject_local_to_global(local_pt, actual_roi)
        return DetectionHit(point=global_pt, score=float(max_val), label=self.label)


class YoloV11OnnxDetector:
    """YOLOv11n ONNX Runtime detector (auto-prioritizes CUDAExecutionProvider)."""

    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        conf_threshold: float = 0.45,
        target_class: Optional[int] = None,
    ) -> None:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        preferred = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        try:
            self.session = ort.InferenceSession(model_path, providers=preferred)
        except Exception:
            self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

        self.active_providers = self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.target_class = target_class

    def infer_preds(self, roi_bgr: np.ndarray) -> Optional[np.ndarray]:
        resized = cv2.resize(roi_bgr, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        blob = resized[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        outputs = self.session.run(None, {self.input_name: blob})[0]
        # YOLOv11 output shape: [1, 4 + C, N]
        preds = np.squeeze(outputs, axis=0).T
        if preds.ndim != 2 or preds.shape[1] < 5:
            return None
        return preds

    def select_hit(
        self,
        preds: np.ndarray,
        actual_roi: NormBox,
        target_class: Optional[int] = None,
        conf_threshold: Optional[float] = None,
    ) -> Optional[DetectionHit]:
        conf_th = self.conf_threshold if conf_threshold is None else conf_threshold
        cls_filter = self.target_class if target_class is None else target_class

        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(preds)), cls_ids]
        mask = confs >= conf_th
        if cls_filter is not None:
            mask &= cls_ids == cls_filter
        if not np.any(mask):
            return None

        best_idx = int(np.argmax(confs[mask]))
        row = preds[mask][best_idx]
        best_conf = float(confs[mask][best_idx])
        best_cls = int(cls_ids[mask][best_idx])
        cx, cy = float(row[0]) / self.input_size, float(row[1]) / self.input_size
        global_pt = backproject_local_to_global(NormPoint(cx, cy), actual_roi)
        return DetectionHit(point=global_pt, score=best_conf, label=f"cls_{best_cls}")

    def detect(
        self,
        roi_bgr: np.ndarray,
        actual_roi: NormBox,
        target_class: Optional[int] = None,
        conf_threshold: Optional[float] = None,
    ) -> Optional[DetectionHit]:
        preds = self.infer_preds(roi_bgr)
        if preds is None:
            return None
        return self.select_hit(preds, actual_roi, target_class=target_class, conf_threshold=conf_threshold)


class RealtimePixelLoop:
    """20-30Hz real-time pixel closed loop with cooldown & latency telemetry."""

    def __init__(
        self,
        video_source: VideoSource,
        touch_bus: TouchBus,
        detector: Optional[PixelDetector] = None,
        roi: NormBox = NormBox(0.0, 0.0, 1.0, 1.0),
        target_hz: float = 25.0,
        cooldown_s: float = 0.35,
        humanize: bool = False,
        safety_guard: Optional[SafetyGuard] = None,
        policy: Optional["TrackAPolicy"] = None,
    ) -> None:
        if detector is None and policy is None:
            raise ValueError("RealtimePixelLoop requires either detector or policy")
        self.video_source = video_source
        self.touch_bus = touch_bus
        self.detector = detector
        self.policy = policy
        self.roi = roi
        self.period_s = 1.0 / max(1.0, target_hz)
        self.cooldown_s = cooldown_s
        self.humanize = humanize
        self.safety_guard = safety_guard

        self._stop_event = threading.Event()
        self._last_tap_ts: Optional[float] = None
        self.latencies_ms: List[float] = []
        self.hit_count: int = 0
        self.stop_reason: str = ""

    def step_once(self, frame: Optional[np.ndarray] = None) -> Optional[DetectionHit]:
        t0 = time.perf_counter()
        if frame is None:
            pkt = self.video_source.get_latest_frame()
            if pkt is None:
                return None
            frame = pkt.frame

        if self.safety_guard is not None:
            violation = self.safety_guard.check_frame(frame)
            if violation is not None:
                raise RuntimeError(f"Track A halted by SafetyGuard: {violation.reason}")

        hit: Optional[DetectionHit] = None
        if self.policy is not None:
            now = time.perf_counter()
            decision = self.policy.evaluate(frame, now, global_cooldown_s=self.cooldown_s)
            if decision is not None:
                pt = decision.point or self.roi.center
                if decision.action == "tap":
                    self.touch_bus.tap(pt, humanize=self.humanize)
                    self.hit_count += 1
                elif decision.action == "swipe" and decision.end_point is not None:
                    self.touch_bus.swipe(
                        pt, decision.end_point, duration_ms=decision.duration_ms, humanize=self.humanize
                    )
                    self.hit_count += 1
                elif decision.action == "long_press":
                    self.touch_bus.long_press(pt, duration_ms=decision.duration_ms, humanize=self.humanize)
                    self.hit_count += 1
                elif decision.action == "back":
                    self.touch_bus.press_back()
                    self.hit_count += 1
                if decision.stop_after_trigger:
                    self.stop_reason = f"policy:{decision.rule_id}"
                    self._stop_event.set()
                hit = DetectionHit(point=pt, score=decision.score, label=decision.rule_id)
        else:
            assert self.detector is not None
            roi_bgr, actual_roi = crop_image_by_norm_box(frame, self.roi)
            hit = self.detector.detect(roi_bgr, actual_roi)
            now = time.perf_counter()
            if hit is not None and (self._last_tap_ts is None or (now - self._last_tap_ts) >= self.cooldown_s):
                self.touch_bus.tap(hit.point, humanize=self.humanize)
                self._last_tap_ts = now
                self.hit_count += 1

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.latencies_ms.append(dt_ms)
        return hit

    def run(self, max_cycles: Optional[int] = None) -> Dict[str, float]:
        self._stop_event.clear()
        self.stop_reason = ""
        if self.policy is not None:
            self.policy.reset()
        cycles = 0
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            self.step_once()
            cycles += 1
            if max_cycles is not None and cycles >= max_cycles:
                break
            remaining = self.period_s - (time.perf_counter() - t0)
            if remaining > 0:
                self._stop_event.wait(remaining)
        return self.stats()

    def stop(self) -> None:
        self._stop_event.set()

    def stats(self) -> Dict[str, float]:
        if not self.latencies_ms:
            return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "hits": 0}
        arr = np.asarray(self.latencies_ms, dtype=np.float64)
        return {
            "count": float(len(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "hits": float(self.hit_count),
        }
