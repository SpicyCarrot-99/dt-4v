"""2x3 Geometric Affine Calibrator (M_geo) with damped ridge LS, outlier gate, and decay."""
from __future__ import annotations

import time
from typing import Optional, Tuple

import numpy as np

from src.common.coords import NormPoint
from src.shell.store import ShellMemoryStore


IDENTITY_2X3 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
_UNIT_CORNERS = np.array(
    [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
    dtype=np.float64,
)


def orientation_bucket_from_shape(height: int, width: int) -> str:
    """Bucket frame shape into orientation + rounded aspect ratio."""
    orient = "portrait" if height >= width else "landscape"
    ratio = round(float(width) / float(max(1, height)), 2)
    return f"{orient}_{ratio:.2f}"


class GeoCalibrator:
    """Online 2x3 affine calibrator per (device_id, package, orientation_bucket)."""

    def __init__(
        self,
        store: ShellMemoryStore,
        ridge_linear: float = 6.0,
        ridge_trans: float = 1.5,
        max_shift: float = 0.08,
        scale_bounds: Tuple[float, float] = (0.92, 1.08),
        max_shear: float = 0.04,
        outlier_threshold: float = 0.12,
        step_damping: float = 0.5,
    ) -> None:
        self.store = store
        self.ridge_linear = float(ridge_linear)
        self.ridge_trans = float(ridge_trans)
        self.max_shift = float(max_shift)
        self.scale_bounds = (float(scale_bounds[0]), float(scale_bounds[1]))
        self.max_shear = float(max_shear)
        self.outlier_threshold = float(outlier_threshold)
        self.step_damping = float(step_damping)

    def get_matrix(
        self,
        device_id: str,
        package: str,
        orientation_bucket: str,
        app_version: str = "",
        now: Optional[float] = None,
    ) -> np.ndarray:
        rec = self.store.get_geo_record(device_id, package, orientation_bucket)
        if rec is None:
            return IDENTITY_2X3.copy()
        mat, stored_ver, _, updated_at = rec
        if app_version and stored_ver and app_version != stored_ver:
            return IDENTITY_2X3.copy()
        ts = time.time() if now is None else float(now)
        d = self.store.decay_factor(ts - updated_at)
        return IDENTITY_2X3 + d * (mat - IDENTITY_2X3)

    def calibrate(
        self,
        pt: NormPoint,
        device_id: str,
        package: str,
        orientation_bucket: str,
        app_version: str = "",
        now: Optional[float] = None,
    ) -> NormPoint:
        m = self.get_matrix(device_id, package, orientation_bucket, app_version=app_version, now=now)
        nx = float(m[0, 0] * pt.x + m[0, 1] * pt.y + m[0, 2])
        ny = float(m[1, 0] * pt.x + m[1, 1] * pt.y + m[1, 2])
        return NormPoint(nx, ny)

    def _clamp_matrix(self, m_cand: np.ndarray, m_curr: np.ndarray) -> np.ndarray:
        m = np.array(m_cand, dtype=np.float64, copy=True)
        m[0, 0] = min(self.scale_bounds[1], max(self.scale_bounds[0], m[0, 0]))
        m[1, 1] = min(self.scale_bounds[1], max(self.scale_bounds[0], m[1, 1]))
        m[0, 1] = min(self.max_shear, max(-self.max_shear, m[0, 1]))
        m[1, 0] = min(self.max_shear, max(-self.max_shear, m[1, 0]))

        # Cumulative corner shift bound relative to identity
        delta_cum = (m - IDENTITY_2X3) @ _UNIT_CORNERS.T
        max_cum = float(np.max(np.abs(delta_cum)))
        if max_cum > self.max_shift and max_cum > 1e-12:
            m = IDENTITY_2X3 + (self.max_shift / max_cum) * (m - IDENTITY_2X3)

        # Single-step corner shift bound (convex combination preserves all bounds above)
        delta_step = (m - m_curr) @ _UNIT_CORNERS.T
        max_step = float(np.max(np.abs(delta_step)))
        if max_step > self.max_shift and max_step > 1e-12:
            alpha = self.max_shift / max_step
            m = m_curr + alpha * (m - m_curr)
        return m

    def update(
        self,
        pred_xy: NormPoint,
        true_xy: NormPoint,
        device_id: str,
        package: str,
        orientation_bucket: str,
        app_version: str = "",
        weight: float = 1.0,
        now: Optional[float] = None,
    ) -> bool:
        if (
            abs(true_xy.x - pred_xy.x) > self.outlier_threshold
            or abs(true_xy.y - pred_xy.y) > self.outlier_threshold
        ):
            return False

        ts = time.time() if now is None else float(now)
        rec = self.store.get_geo_record(device_id, package, orientation_bucket)
        stored_ver = rec[1] if rec is not None else ""
        effective_ver = app_version or stored_ver
        purge_other = bool(app_version and app_version != stored_ver)

        m_curr = self.get_matrix(
            device_id, package, orientation_bucket, app_version=effective_ver, now=ts
        )
        samples = self.store.save_geo_sample_and_fetch(
            device_id=device_id,
            package=package,
            orientation_bucket=orientation_bucket,
            effective_version=effective_ver,
            pred_x=pred_xy.x,
            pred_y=pred_xy.y,
            true_x=true_xy.x,
            true_y=true_xy.y,
            weight=float(weight),
            now=ts,
            purge_other_versions=purge_other,
        )

        arr = np.asarray(samples, dtype=np.float64)
        px, py, tx, ty, w_raw, c_ts = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
        decays = np.array([self.store.decay_factor(ts - float(t)) for t in c_ts], dtype=np.float64)
        weights = w_raw * decays

        X = np.column_stack([px, py, np.ones_like(px)])
        Y_res = np.column_stack([tx - px, ty - py])
        Xw = X * weights[:, None]
        R = np.diag([self.ridge_linear, self.ridge_linear, self.ridge_trans])
        theta = np.linalg.solve(X.T @ Xw + R, Xw.T @ Y_res)  # (3, 2)
        m_solved = IDENTITY_2X3 + theta.T

        m_cand = (1.0 - self.step_damping) * m_curr + self.step_damping * m_solved
        m_new = self._clamp_matrix(m_cand, m_curr)

        self.store.commit_geo_calibration(
            device_id=device_id,
            package=package,
            orientation_bucket=orientation_bucket,
            app_version=effective_ver,
            matrix=m_new,
            sample_count=len(samples),
            now=ts,
        )
        return True
