"""8x12 block-grid settle detector with automatic dynamic animation/carousel masking."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional
import numpy as np

from src.common.coords import NormBox
from src.common.imaging import compute_block_grid_similarity, to_gray


@dataclass(frozen=True)
class SettleResult:
    settled: bool
    frame: Optional[np.ndarray] = None
    dirty_roi: Optional[NormBox] = None
    static_similarity: float = 0.0
    dynamic_block_ratio: float = 0.0


class SettleDetector:
    """12x8 (8 cols x 12 rows) block-grid frame differencing settle detector.

    Automatically masks out continuously animating/carousel blocks and emits
    as soon as remaining static blocks stay >= 0.97 similar for >= 100ms.
    """

    def __init__(
        self,
        rows: int = 12,
        cols: int = 8,
        sim_threshold: float = 0.97,
        settle_ms: float = 100.0,
        block_change_sim: float = 0.95,
        dynamic_window: int = 6,
        dynamic_hits_threshold: int = 3,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.sim_threshold = sim_threshold
        self.settle_s = settle_ms / 1000.0
        self.block_change_sim = block_change_sim
        self.dynamic_window = dynamic_window
        self.dynamic_hits_threshold = dynamic_hits_threshold

        self._prev_gray: Optional[np.ndarray] = None
        self._stable_since: Optional[float] = None
        self._change_counts = np.zeros((rows, cols), dtype=np.int32)
        self._obs_count: int = 0
        self._dynamic_mask = np.zeros((rows, cols), dtype=bool)
        self._dirty_mask = np.zeros((rows, cols), dtype=bool)

    def reset(self) -> None:
        self._prev_gray = None
        self._stable_since = None
        self._change_counts.fill(0)
        self._obs_count = 0
        self._dynamic_mask.fill(False)
        self._dirty_mask.fill(False)

    def _dirty_mask_to_norm_box(self) -> NormBox:
        ys, xs = np.where(self._dirty_mask)
        if len(xs) == 0:
            return NormBox(0.0, 0.0, 1.0, 1.0)
        x1 = float(xs.min()) / float(self.cols)
        y1 = float(ys.min()) / float(self.rows)
        x2 = float(xs.max() + 1) / float(self.cols)
        y2 = float(ys.max() + 1) / float(self.rows)
        return NormBox(x1, y1, x2, y2)

    def feed(self, frame: np.ndarray, timestamp: Optional[float] = None) -> SettleResult:
        now = time.perf_counter() if timestamp is None else float(timestamp)
        gray = to_gray(frame)

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self.reset()
            self._prev_gray = gray
            self._stable_since = now
            return SettleResult(settled=False, static_similarity=0.0)

        sim_grid = compute_block_grid_similarity(self._prev_gray, gray, rows=self.rows, cols=self.cols)
        changed = sim_grid < self.block_change_sim
        changed_ratio = float(changed.mean())

        # Full-screen transition (>70% blocks changed): reset dynamic mask & timer
        if changed_ratio > 0.70:
            self._change_counts.fill(0)
            self._obs_count = 0
            self._dynamic_mask.fill(False)
            self._dirty_mask = changed.copy()
            self._stable_since = None
            self._prev_gray = gray
            return SettleResult(settled=False, static_similarity=float(sim_grid.mean()), dynamic_block_ratio=0.0)

        self._dirty_mask |= changed
        self._obs_count += 1
        self._change_counts += changed.astype(np.int32)
        if self._obs_count >= self.dynamic_window:
            # Decay counts periodically to adapt when animation stops
            candidate_dyn = self._change_counts >= self.dynamic_hits_threshold
            # Only mask if at least 30% static blocks remain
            if float((~candidate_dyn).mean()) >= 0.30:
                self._dynamic_mask = candidate_dyn
            if self._obs_count % self.dynamic_window == 0:
                self._change_counts = (self._change_counts // 2).astype(np.int32)

        static_mask = ~self._dynamic_mask
        static_sim = float(sim_grid[static_mask].mean()) if np.any(static_mask) else float(sim_grid.mean())
        dyn_ratio = float(self._dynamic_mask.mean())

        self._prev_gray = gray
        if static_sim >= self.sim_threshold:
            if self._stable_since is None:
                self._stable_since = now
            if (now - self._stable_since) >= self.settle_s:
                return SettleResult(
                    settled=True,
                    frame=frame,
                    dirty_roi=self._dirty_mask_to_norm_box(),
                    static_similarity=static_sim,
                    dynamic_block_ratio=dyn_ratio,
                )
        else:
            self._stable_since = None

        return SettleResult(
            settled=False,
            static_similarity=static_sim,
            dynamic_block_ratio=dyn_ratio,
        )
