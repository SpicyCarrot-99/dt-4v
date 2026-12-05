"""16x24 State Grid Reward/Penalty Matrix (W_grid) with fast skeleton hash and avoidance."""
from __future__ import annotations

import math
import time
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.common.coords import NormPoint
from src.common.imaging import hamming_distance
from src.shell.store import ShellMemoryStore


def compute_skeleton_hash(frame: np.ndarray) -> str:
    """Fast (<0.5ms on 1080x2400) 64-bit page-skeleton hash excluding system bars and DCT DC."""
    h, w = frame.shape[:2]
    y1 = int(h * 0.06)
    y2 = max(y1 + 1, h - int(h * 0.05))
    body = frame[y1:y2, :]

    bh, bw = body.shape[:2]
    step_y = max(1, bh // 192)
    step_x = max(1, bw // 128)
    sub = body[::step_y, ::step_x]

    tiny = cv2.resize(sub, (16, 24), interpolation=cv2.INTER_AREA)
    if tiny.ndim == 3:
        tiny_gray = cv2.cvtColor(tiny, cv2.COLOR_BGR2GRAY)
    else:
        tiny_gray = tiny

    dct = cv2.dct(tiny_gray.astype(np.float32))
    low = dct[:8, :8].flatten()
    med = float(np.median(low[1:]))
    bits = 0
    for b in (low > med):
        bits = (bits << 1) | int(b)
    return f"{bits:016x}"


class GridWeightMatrix:
    """16x24 (cols x rows -> shape (24, 16)) state-bound reward/penalty weight matrix."""

    def __init__(
        self,
        store: ShellMemoryStore,
        cols: int = 16,
        rows: int = 24,
        min_weight: float = 0.10,
        max_weight: float = 2.00,
        low_weight_threshold: float = 0.55,
        max_hamming: int = 4,
        max_adjust_shift: float = 0.08,
    ) -> None:
        self.store = store
        self.cols = int(cols)
        self.rows = int(rows)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.low_weight_threshold = float(low_weight_threshold)
        self.max_hamming = int(max_hamming)
        self.max_adjust_shift = float(max_adjust_shift)

    def _to_cell(self, pt: NormPoint) -> Tuple[int, int]:
        col = min(self.cols - 1, max(0, int(pt.x * self.cols)))
        row = min(self.rows - 1, max(0, int(pt.y * self.rows)))
        return row, col

    def _cell_center(self, row: int, col: int) -> NormPoint:
        return NormPoint((col + 0.5) / float(self.cols), (row + 0.5) / float(self.rows))

    @staticmethod
    def _ver_compatible(app_version: str, stored_ver: str) -> bool:
        return not app_version or not stored_ver or app_version == stored_ver

    def resolve_skeleton_key(
        self,
        package: str,
        activity: str,
        skeleton_hash: str,
        app_version: str = "",
    ) -> str:
        pages = self.store.list_page_skeletons(package, activity)
        if skeleton_hash in pages and self._ver_compatible(app_version, pages[skeleton_hash][0]):
            return skeleton_hash

        if self.max_hamming <= 0 or not pages:
            return skeleton_hash

        try:
            target_int = int(skeleton_hash, 16)
        except ValueError:
            return skeleton_hash

        best_key: Optional[str] = None
        best_dist = self.max_hamming + 1
        for k, (stored_ver, _) in pages.items():
            if not self._ver_compatible(app_version, stored_ver):
                continue
            try:
                dist = hamming_distance(target_int, int(k, 16))
            except ValueError:
                continue
            if dist <= self.max_hamming and dist < best_dist:
                best_dist = dist
                best_key = k
        return best_key if best_key is not None else skeleton_hash

    def get_grid(
        self,
        package: str,
        activity: str,
        skeleton_hash: str,
        app_version: str = "",
        now: Optional[float] = None,
    ) -> np.ndarray:
        canon = self.resolve_skeleton_key(package, activity, skeleton_hash, app_version=app_version)
        rec = self.store.get_grid_record(package, activity, canon, rows=self.rows, cols=self.cols)
        if rec is None:
            return np.ones((self.rows, self.cols), dtype=np.float32)
        grid, stored_ver, _, updated_at = rec
        if not self._ver_compatible(app_version, stored_ver):
            return np.ones((self.rows, self.cols), dtype=np.float32)
        ts = time.time() if now is None else float(now)
        d = self.store.decay_factor(ts - updated_at)
        decayed = 1.0 + d * (grid - 1.0)
        return np.clip(decayed, self.min_weight, self.max_weight).astype(np.float32)

    def record_outcome(
        self,
        pt: NormPoint,
        success: bool,
        package: str,
        activity: str,
        skeleton_hash: str,
        app_version: str = "",
        now: Optional[float] = None,
    ) -> np.ndarray:
        ts = time.time() if now is None else float(now)
        canon = self.resolve_skeleton_key(package, activity, skeleton_hash, app_version=app_version)
        rec = self.store.get_grid_record(package, activity, canon, rows=self.rows, cols=self.cols)
        stored_ver = rec[1] if rec is not None else ""
        ver_ok = self._ver_compatible(app_version, stored_ver)
        effective_ver = app_version or (stored_ver if ver_ok else "")
        prev_cnt = rec[2] if (rec is not None and ver_ok) else 0

        grid = self.get_grid(package, activity, canon, app_version=effective_ver, now=ts).copy()
        row, col = self._to_cell(pt)

        center_mult = 1.15 if success else 0.65
        nbr_mult = 1.04 if success else 0.85

        r0, r1 = max(0, row - 1), min(self.rows, row + 2)
        c0, c1 = max(0, col - 1), min(self.cols, col + 2)
        grid[r0:r1, c0:c1] *= nbr_mult
        # Undo neighbor mult at center and apply center_mult cleanly
        grid[row, col] = (grid[row, col] / nbr_mult) * center_mult
        np.clip(grid, self.min_weight, self.max_weight, out=grid)

        self.store.upsert_grid_record(
            package=package,
            activity=activity,
            skeleton_hash=canon,
            app_version=effective_ver,
            grid=grid,
            update_count=prev_cnt + 1,
            now=ts,
        )
        return grid

    def score_point(
        self,
        pt: NormPoint,
        package: str,
        activity: str,
        skeleton_hash: str,
        app_version: str = "",
        now: Optional[float] = None,
    ) -> float:
        grid = self.get_grid(package, activity, skeleton_hash, app_version=app_version, now=now)
        row, col = self._to_cell(pt)
        return float(grid[row, col])

    def adjust_point(
        self,
        pt: NormPoint,
        package: str,
        activity: str,
        skeleton_hash: str,
        app_version: str = "",
        now: Optional[float] = None,
    ) -> Tuple[NormPoint, float, bool]:
        grid = self.get_grid(package, activity, skeleton_hash, app_version=app_version, now=now)
        row, col = self._to_cell(pt)
        curr_w = float(grid[row, col])
        if curr_w >= self.low_weight_threshold:
            return pt, curr_w, False

        best_pt: Optional[NormPoint] = None
        best_w = curr_w
        best_score = -1.0

        for dr in range(-2, 3):
            nr = row + dr
            if nr < 0 or nr >= self.rows:
                continue
            for dc in range(-2, 3):
                nc = col + dc
                if nc < 0 or nc >= self.cols or (dr == 0 and dc == 0):
                    continue
                w = float(grid[nr, nc])
                if w < curr_w + 0.15:
                    continue
                cand_pt = self._cell_center(nr, nc)
                dist = math.hypot(cand_pt.x - pt.x, cand_pt.y - pt.y)
                if dist > self.max_adjust_shift:
                    continue
                score = w / (1.0 + 0.75 * dist)
                if score > best_score:
                    best_score = score
                    best_w = w
                    best_pt = cand_pt

        if best_pt is not None:
            return best_pt, best_w, True
        return pt, curr_w, False

    def rerank_candidates(
        self,
        candidates: Sequence[Tuple[NormPoint, float]],
        package: str,
        activity: str,
        skeleton_hash: str,
        app_version: str = "",
        now: Optional[float] = None,
    ) -> List[Tuple[NormPoint, float]]:
        grid = self.get_grid(package, activity, skeleton_hash, app_version=app_version, now=now)
        scored: List[Tuple[float, NormPoint, float]] = []
        for pt, conf in candidates:
            row, col = self._to_cell(pt)
            w = float(grid[row, col])
            scored.append((float(conf) * w, pt, float(conf)))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [(pt, conf) for _, pt, conf in scored]

    def get_avoid_points(
        self,
        package: str,
        activity: str,
        skeleton_hash: str,
        app_version: str = "",
        threshold: float = 0.45,
        limit: int = 8,
        now: Optional[float] = None,
    ) -> List[NormPoint]:
        grid = self.get_grid(package, activity, skeleton_hash, app_version=app_version, now=now)
        rows, cols = np.where(grid < float(threshold))
        if len(rows) == 0:
            return []
        vals = grid[rows, cols]
        order = np.argsort(vals)[: max(1, int(limit))]
        return [self._cell_center(int(rows[i]), int(cols[i])) for i in order]
