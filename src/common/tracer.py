"""SessionTracer: append-only JSONL step trace with optional annotated before/after thumbnails."""
from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Any, Dict, Optional, Sequence, Tuple


class SessionTracer:
    """Records every Track B step to `<trace_dir>/trace.jsonl`. Never raises on I/O errors."""

    def __init__(self, trace_dir: str, save_images: bool = True, max_thumb_dim: int = 640) -> None:
        self.trace_dir = str(trace_dir)
        self.save_images = bool(save_images)
        self.max_thumb_dim = max(32, int(max_thumb_dim))
        self._step_counter = 0
        self._ensure_dir()

    @property
    def jsonl_path(self) -> str:
        return os.path.join(self.trace_dir, "trace.jsonl")

    def _ensure_dir(self) -> bool:
        try:
            os.makedirs(self.trace_dir, exist_ok=True)
            return True
        except OSError:
            return False

    @staticmethod
    def _xy(pt: Any) -> Optional[Tuple[float, float]]:
        if pt is None:
            return None
        try:
            if hasattr(pt, "x") and hasattr(pt, "y"):
                return float(pt.x), float(pt.y)
            return float(pt[0]), float(pt[1])
        except (TypeError, ValueError, IndexError):
            return None

    def _save_image(
        self,
        frame: Any,
        name: str,
        raw_xy: Optional[Tuple[float, float]] = None,
        exec_xy: Optional[Tuple[float, float]] = None,
    ) -> Optional[str]:
        if frame is None or not self.save_images:
            return None
        try:
            import cv2

            h, w = frame.shape[:2]
            scale = min(1.0, self.max_thumb_dim / float(max(h, w)))
            img = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale)))) if scale < 1.0 else frame.copy()
            ih, iw = img.shape[:2]
            if raw_xy is not None:
                cv2.circle(img, (int(raw_xy[0] * iw), int(raw_xy[1] * ih)), 8, (0, 0, 255), 2)
            if exec_xy is not None:
                cv2.circle(img, (int(exec_xy[0] * iw), int(exec_xy[1] * ih)), 5, (0, 255, 0), 2)
            if not self._ensure_dir():
                return None
            path = os.path.join(self.trace_dir, name)
            ok, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not ok:
                return None
            # Counters restart per run, but the JSONL (and plugin's traces/latest)
            # is shared. Reserve instead of replacing an image from another run.
            try:
                out = open(path, "xb")
            except FileExistsError:
                out = tempfile.NamedTemporaryFile(
                    dir=self.trace_dir, prefix=os.path.splitext(name)[0] + "_",
                    suffix=".jpg", delete=False,
                )
            try:
                with out:
                    out.write(jpeg)
            except OSError:
                os.unlink(out.name)  # Only the file this writer exclusively created.
                raise
            return os.path.basename(out.name)
        except Exception:
            return None

    def record_step(
        self,
        *,
        session_uuid: str = "",
        step_idx: Optional[int] = None,
        intent_key: str = "",
        prompt: str = "",
        package: str = "",
        activity: str = "",
        app_version: str = "",
        layer_used: str = "",
        action: str = "",
        raw_xy: Any = None,
        calibrated_xy: Any = None,
        exec_xy: Any = None,
        grid_adjusted: bool = False,
        grid_weight: float = 1.0,
        state_changed: bool = False,
        success: bool = False,
        escalated: bool = False,
        blocked_reason: Optional[str] = None,
        latency_ms: float = 0.0,
        shell_overhead_ms: float = 0.0,
        before_frame: Any = None,
        after_frame: Any = None,
    ) -> None:
        try:
            self._step_counter += 1
            idx = self._step_counter
            raw = self._xy(raw_xy)
            cal = self._xy(calibrated_xy)
            ex = self._xy(exec_xy)
            before_name = self._save_image(before_frame, f"step_{idx:03d}_before.jpg", raw, ex)
            after_name = self._save_image(after_frame, f"step_{idx:03d}_after.jpg")
            rec: Dict[str, Any] = {
                "session_uuid": str(session_uuid or ""),
                "step_index": idx,
                "step_idx": int(step_idx) if step_idx is not None else (idx - 1),
                "timestamp": time.time(),
                "intent_key": intent_key,
                "prompt": prompt,
                "package": package,
                "activity": activity,
                "app_version": app_version,
                "layer_used": layer_used,
                "action": action,
                "raw_xy": list(raw) if raw else None,
                "calibrated_xy": list(cal) if cal else None,
                "exec_xy": list(ex) if ex else None,
                "grid_adjusted": bool(grid_adjusted),
                "grid_weight": float(grid_weight),
                "state_changed": bool(state_changed),
                "success": bool(success),
                "escalated": bool(escalated),
                "blocked_reason": blocked_reason,
                "latency_ms": float(latency_ms),
                "shell_overhead_ms": float(shell_overhead_ms),
                "before_image": before_name,
                "after_image": after_name,
            }
            if not self._ensure_dir():
                return
            with open(self.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            return
