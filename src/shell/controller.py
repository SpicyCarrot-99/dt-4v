"""Shell-Main Controller: coordinates M_geo & 16x24 W_grid around frozen Main Core."""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.common.coords import NormPoint
from src.common.types import ForegroundApp
from src.shell.geo_calibrator import GeoCalibrator, orientation_bucket_from_shape
from src.shell.grid_matrix import GridWeightMatrix, compute_skeleton_hash
from src.shell.store import ShellMemoryStore


@dataclass(frozen=True)
class ShellContext:
    device_id: str
    package: str
    activity: str
    orientation_bucket: str
    skeleton_hash: str
    app_version: str = ""
    avoid_points: List[NormPoint] = field(default_factory=list)
    overhead_ms: float = 0.0


@dataclass(frozen=True)
class TapTransformResult:
    raw_point: NormPoint
    calibrated_point: NormPoint
    exec_point: NormPoint
    grid_weight: float
    grid_adjusted: bool
    overhead_ms: float


class ShellController:
    """Thin (<5ms) adaptive Shell wrapping frozen Main Core VLM/UTG modules."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        conn: Optional[sqlite3.Connection] = None,
        store: Optional[ShellMemoryStore] = None,
        half_life_days: float = 14.0,
    ) -> None:
        self.store = store if store is not None else ShellMemoryStore(
            db_path=db_path, conn=conn, half_life_days=half_life_days
        )
        self.geo = GeoCalibrator(self.store)
        self.grid = GridWeightMatrix(self.store)
        self.overhead_samples_ms: List[float] = []

    @staticmethod
    def _geo_bucket(orientation_bucket: str, tier: str) -> str:
        return f"{orientation_bucket}|{tier}"

    def _record_ms(self, dt_ms: float) -> float:
        self.overhead_samples_ms.append(dt_ms)
        if len(self.overhead_samples_ms) > 512:
            self.overhead_samples_ms = self.overhead_samples_ms[-512:]
        return dt_ms

    def prepare_step(
        self,
        frame: np.ndarray,
        fg: ForegroundApp,
        device_id: str = "default",
        app_version: str = "",
    ) -> ShellContext:
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        orient = orientation_bucket_from_shape(h, w)
        skel = compute_skeleton_hash(frame)
        avoid = self.grid.get_avoid_points(fg.package, fg.activity, skel, app_version=app_version)
        dt_ms = self._record_ms((time.perf_counter() - t0) * 1000.0)
        return ShellContext(
            device_id=device_id,
            package=fg.package,
            activity=fg.activity,
            orientation_bucket=orient,
            skeleton_hash=skel,
            app_version=app_version,
            avoid_points=avoid,
            overhead_ms=dt_ms,
        )

    def transform_tap(
        self,
        raw_pt: NormPoint,
        layer_used: str,
        ctx: ShellContext,
    ) -> TapTransformResult:
        t0 = time.perf_counter()
        if layer_used in ("l15", "l2"):
            cal_pt = self.geo.calibrate(
                raw_pt,
                device_id=ctx.device_id,
                package=ctx.package,
                orientation_bucket=self._geo_bucket(ctx.orientation_bucket, layer_used),
                app_version=ctx.app_version,
            )
        else:
            cal_pt = raw_pt

        exec_pt, weight, adjusted = self.grid.adjust_point(
            cal_pt,
            package=ctx.package,
            activity=ctx.activity,
            skeleton_hash=ctx.skeleton_hash,
            app_version=ctx.app_version,
        )
        dt_ms = self._record_ms((time.perf_counter() - t0) * 1000.0)
        return TapTransformResult(
            raw_point=raw_pt,
            calibrated_point=cal_pt,
            exec_point=exec_pt,
            grid_weight=weight,
            grid_adjusted=adjusted,
            overhead_ms=dt_ms,
        )

    def record_step_outcome(
        self,
        exec_pt: NormPoint,
        success: bool,
        ctx: ShellContext,
        prev_failed_attempt: Optional[Dict[str, Any]] = None,
        alert_present: bool = False,
    ) -> Tuple[bool, float]:
        t0 = time.perf_counter()
        self.grid.record_outcome(
            exec_pt,
            success=success,
            package=ctx.package,
            activity=ctx.activity,
            skeleton_hash=ctx.skeleton_hash,
            app_version=ctx.app_version,
        )

        geo_updated = False
        if success and not alert_present and prev_failed_attempt is not None:
            prev_layer = str(prev_failed_attempt.get("layer", ""))
            prev_raw = prev_failed_attempt.get("raw_point")
            if (
                prev_layer in ("l15", "l2")
                and isinstance(prev_raw, NormPoint)
                and not bool(prev_failed_attempt.get("grid_adjusted", False))
                and prev_failed_attempt.get("package") == ctx.package
                and prev_failed_attempt.get("orientation_bucket") == ctx.orientation_bucket
                and max(abs(exec_pt.x - prev_raw.x), abs(exec_pt.y - prev_raw.y)) <= 0.08
            ):
                geo_updated = self.geo.update(
                    pred_xy=prev_raw,
                    true_xy=exec_pt,
                    device_id=ctx.device_id,
                    package=ctx.package,
                    orientation_bucket=self._geo_bucket(ctx.orientation_bucket, prev_layer),
                    app_version=ctx.app_version,
                    weight=0.5,
                )

        dt_ms = self._record_ms((time.perf_counter() - t0) * 1000.0)
        return geo_updated, dt_ms

    def record_manual_correction(
        self,
        pred_pt: NormPoint,
        true_pt: NormPoint,
        package: str,
        orientation_bucket: str,
        device_id: str = "default",
        tier: str = "l15",
        app_version: str = "",
        weight: float = 1.0,
    ) -> bool:
        clean_orient = orientation_bucket
        for suffix in ("|l15", "|l2"):
            if clean_orient.endswith(suffix):
                clean_orient = clean_orient[: -len(suffix)]
                break
        return self.geo.update(
            pred_xy=pred_pt,
            true_xy=true_pt,
            device_id=device_id,
            package=package,
            orientation_bucket=self._geo_bucket(clean_orient, tier),
            app_version=app_version,
            weight=weight,
        )

    def inspect_status(self, package: Optional[str] = None) -> Dict[str, Any]:
        geo_records = self.store.list_geo_records(package=package)
        grid_records = self.store.list_grid_summary(package=package)
        return {
            "db_exists": True,
            "geo_count": len(geo_records),
            "grid_count": len(grid_records),
            "geo_records": geo_records,
            "grid_records": grid_records,
        }

    def reset_memory(self, package: Optional[str] = None) -> Dict[str, int]:
        return self.store.reset_memory(package=package)

    def stats(self) -> Dict[str, float]:
        if not self.overhead_samples_ms:
            return {"count": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        arr = np.asarray(self.overhead_samples_ms, dtype=np.float64)
        return {
            "count": float(len(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(np.max(arr)),
        }

    def close(self) -> None:
        self.store.close()
