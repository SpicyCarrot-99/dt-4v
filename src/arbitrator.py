"""Zero-model-overhead Track A / Track B Arbitrator."""
from __future__ import annotations

from typing import Iterable, Optional
import numpy as np

from src.common.imaging import compute_block_diff_entropy, compute_block_grid_similarity, to_gray
from src.common.types import ForegroundApp, TrackMode


DEFAULT_REALTIME_PACKAGES = (
    "com.miHoYo.",
    "com.HoYoverse.",
    "com.kurogame.",
    "com.tencent.tmgp.",
    "com.netease.",
    "com.riotgames.",
)


class TrackArbitrator:
    """Switches between Track A (real-time pixel) and Track B (daily app) with zero model cost."""

    def __init__(
        self,
        realtime_pkg_prefixes: Iterable[str] = DEFAULT_REALTIME_PACKAGES,
        entropy_threshold: float = 4.0,
        active_ratio_threshold: float = 0.35,
        hysteresis_frames: int = 3,
    ) -> None:
        self.realtime_pkg_prefixes = tuple(realtime_pkg_prefixes)
        self.entropy_threshold = entropy_threshold
        self.active_ratio_threshold = active_ratio_threshold
        self.hysteresis_frames = hysteresis_frames

        self._prev_gray: Optional[np.ndarray] = None
        self._high_motion_streak: int = 0
        self._low_motion_streak: int = 0
        self._current_mode: TrackMode = TrackMode.TRACK_B

    def decide(
        self,
        fg: ForegroundApp,
        frame: Optional[np.ndarray] = None,
        force_track: Optional[TrackMode] = None,
    ) -> TrackMode:
        if force_track is not None:
            self._current_mode = force_track
            return force_track

        pkg = fg.package or ""
        if any(pkg.startswith(p) for p in self.realtime_pkg_prefixes):
            self._current_mode = TrackMode.TRACK_A
            return TrackMode.TRACK_A

        if frame is not None:
            gray = to_gray(frame)
            if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
                sim = compute_block_grid_similarity(self._prev_gray, gray, rows=12, cols=8)
                entropy, _, active_ratio = compute_block_diff_entropy(sim)
                if entropy >= self.entropy_threshold and active_ratio >= self.active_ratio_threshold:
                    self._high_motion_streak += 1
                    self._low_motion_streak = 0
                    if self._high_motion_streak >= self.hysteresis_frames:
                        self._current_mode = TrackMode.TRACK_A
                else:
                    self._low_motion_streak += 1
                    self._high_motion_streak = 0
                    if self._low_motion_streak >= self.hysteresis_frames:
                        self._current_mode = TrackMode.TRACK_B
            self._prev_gray = gray
        else:
            self._current_mode = TrackMode.TRACK_B

        return self._current_mode
