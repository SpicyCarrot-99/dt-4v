"""Shell-Main Controller: coordinates M_geo & 16x24 W_grid around frozen Main Core."""
from __future__ import annotations

import math
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.common.coords import NormPoint
from src.common.types import ForegroundApp
from src.shell.geo_calibrator import IDENTITY_2X3, GeoCalibrator, orientation_bucket_from_shape
from src.shell.grid_matrix import GridWeightMatrix, compute_skeleton_hash
from src.shell.route_policy import RoutePolicyMatrix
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
        self.route = RoutePolicyMatrix(self.store)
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

    def should_skip_l15(self, ctx: ShellContext) -> bool:
        t0 = time.perf_counter()
        skip = self.route.should_skip_l15(ctx.package, ctx.activity, app_version=ctx.app_version)
        self._record_ms((time.perf_counter() - t0) * 1000.0)
        return bool(skip)

    def record_tier_outcome(self, tier: str, success: bool, ctx: ShellContext) -> float:
        t0 = time.perf_counter()
        if tier in ("l15", "l2"):
            self.route.record_tier_outcome(
                ctx.package, ctx.activity, tier, bool(success), app_version=ctx.app_version
            )
        return self._record_ms((time.perf_counter() - t0) * 1000.0)

    def inspect_status(self, package: Optional[str] = None) -> Dict[str, Any]:
        geo_records = self.store.list_geo_records(package=package)
        grid_records = self.store.list_grid_summary(package=package)
        route_records = self.store.list_route_summary(package=package)
        return {
            "db_exists": True,
            "geo_count": len(geo_records),
            "grid_count": len(grid_records),
            "route_count": len(route_records),
            "geo_records": geo_records,
            "grid_records": grid_records,
            "route_records": route_records,
        }

    def export_memory(self, package: Optional[str] = None) -> Dict[str, Any]:
        return self.store.export_snapshot(package=package)

    @staticmethod
    def _assert_finite(obj: Any, path: str = "$") -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, float):
            if not math.isfinite(obj):
                raise ValueError(f"non-finite number at {path}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                ShellController._assert_finite(v, f"{path}.{k}")
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                ShellController._assert_finite(v, f"{path}[{i}]")

    @staticmethod
    def _num(rec: Dict[str, Any], key: str, where: str) -> float:
        try:
            val = float(rec[key])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{where}: missing/invalid '{key}'")
        if not math.isfinite(val):
            raise ValueError(f"{where}: non-finite '{key}'")
        return val

    @staticmethod
    def _txt(rec: Dict[str, Any], key: str, where: str, required: bool = True) -> str:
        val = rec.get(key, None)
        if val is None:
            if required:
                raise ValueError(f"{where}: missing '{key}'")
            return ""
        if not isinstance(val, str) or (required and not val):
            raise ValueError(f"{where}: invalid '{key}'")
        return val

    def sanitize_snapshot(self, data: Any) -> Dict[str, Any]:
        if not isinstance(data, dict):
            raise ValueError("snapshot must be a JSON object")
        if data.get("schema_version") != 1 or isinstance(data.get("schema_version"), bool):
            raise ValueError("unsupported schema_version (expected 1)")
        self._assert_finite(data)
        for sect in ("geo_calibrations", "geo_samples", "grid_weights", "route_stats"):
            if not isinstance(data.get(sect, []), list):
                raise ValueError(f"'{sect}' must be a list")

        geo_out = []
        for i, g in enumerate(data.get("geo_calibrations", [])):
            w = f"geo_calibrations[{i}]"
            if not isinstance(g, dict):
                raise ValueError(f"{w}: must be object")
            m = g.get("matrix")
            if not isinstance(m, list) or len(m) != 6:
                raise ValueError(f"{w}: matrix must have 6 numbers")
            try:
                mat = np.asarray(m, dtype=np.float64).reshape((2, 3))
            except (TypeError, ValueError):
                raise ValueError(f"{w}: invalid matrix")
            if not np.all(np.isfinite(mat)):
                raise ValueError(f"{w}: non-finite matrix")
            mat = self.geo._clamp_matrix(mat, IDENTITY_2X3)
            geo_out.append(
                {
                    "device_id": self._txt(g, "device_id", w),
                    "package": self._txt(g, "package", w),
                    "orientation_bucket": self._txt(g, "orientation_bucket", w),
                    "app_version": self._txt(g, "app_version", w, required=False),
                    "matrix": [float(v) for v in mat.reshape(-1)],
                    "sample_count": max(0, int(self._num(g, "sample_count", w))),
                    "updated_at": self._num(g, "updated_at", w),
                }
            )

        sample_out = []
        for i, s in enumerate(data.get("geo_samples", [])):
            w = f"geo_samples[{i}]"
            if not isinstance(s, dict):
                raise ValueError(f"{w}: must be object")
            vals = {k: self._num(s, k, w) for k in ("pred_x", "pred_y", "true_x", "true_y", "weight", "created_at")}
            for k in ("pred_x", "pred_y", "true_x", "true_y"):
                if not 0.0 <= vals[k] <= 1.0:
                    raise ValueError(f"{w}: '{k}' out of [0,1]")
            if vals["weight"] <= 0.0:
                raise ValueError(f"{w}: weight must be > 0")
            sample_out.append(
                {
                    "device_id": self._txt(s, "device_id", w),
                    "package": self._txt(s, "package", w),
                    "orientation_bucket": self._txt(s, "orientation_bucket", w),
                    "app_version": self._txt(s, "app_version", w, required=False),
                    **vals,
                }
            )

        grid_out = []
        cells = self.grid.rows * self.grid.cols
        for i, wrec in enumerate(data.get("grid_weights", [])):
            w = f"grid_weights[{i}]"
            if not isinstance(wrec, dict):
                raise ValueError(f"{w}: must be object")
            arr_in = wrec.get("weights")
            if not isinstance(arr_in, list) or len(arr_in) != cells:
                raise ValueError(f"{w}: weights must have {cells} numbers")
            try:
                arr = np.asarray(arr_in, dtype=np.float64)
            except (TypeError, ValueError):
                raise ValueError(f"{w}: invalid weights")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{w}: non-finite weights")
            arr = np.clip(arr, self.grid.min_weight, self.grid.max_weight)
            grid_out.append(
                {
                    "package": self._txt(wrec, "package", w),
                    "activity": self._txt(wrec, "activity", w, required=False),
                    "skeleton_hash": self._txt(wrec, "skeleton_hash", w),
                    "app_version": self._txt(wrec, "app_version", w, required=False),
                    "weights": [float(v) for v in arr],
                    "update_count": max(0, int(self._num(wrec, "update_count", w))),
                    "updated_at": self._num(wrec, "updated_at", w),
                }
            )

        route_out = []
        for i, r in enumerate(data.get("route_stats", [])):
            w = f"route_stats[{i}]"
            if not isinstance(r, dict):
                raise ValueError(f"{w}: must be object")
            route_out.append(
                {
                    "package": self._txt(r, "package", w),
                    "activity": self._txt(r, "activity", w, required=False),
                    "tier": self._txt(r, "tier", w),
                    "app_version": self._txt(r, "app_version", w, required=False),
                    "alpha_succ": max(1.0, self._num(r, "alpha_succ", w)),
                    "beta_fail": max(1.0, self._num(r, "beta_fail", w)),
                    "probe_counter": max(0, int(self._num(r, "probe_counter", w))),
                    "updated_at": self._num(r, "updated_at", w),
                }
            )

        return {
            "schema_version": 1,
            "geo_calibrations": geo_out,
            "geo_samples": sample_out,
            "grid_weights": grid_out,
            "route_stats": route_out,
        }

    def import_memory(self, data: Any, commit: bool = True) -> Dict[str, int]:
        return self.store.import_snapshot(self.sanitize_snapshot(data), commit=commit)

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
