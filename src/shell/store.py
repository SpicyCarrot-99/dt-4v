"""SQLite-backed Shell memory store with LRU cache, WAL mode, and exponential time decay."""
from __future__ import annotations

from collections import OrderedDict
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class ShellMemoryStore:
    """Thread-safe SQLite + LRU memory store for Shell-Main online calibration."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        conn: Optional[sqlite3.Connection] = None,
        half_life_days: float = 14.0,
        max_cache: int = 256,
        max_geo_samples: int = 64,
        max_grid_per_page: int = 64,
    ) -> None:
        self._owns_conn = conn is None
        self.conn = conn if conn is not None else sqlite3.connect(db_path or ":memory:", check_same_thread=False)
        self.half_life_days = half_life_days
        self.max_cache = max(16, int(max_cache))
        self.max_geo_samples = max(4, int(max_geo_samples))
        self.max_grid_per_page = max(4, int(max_grid_per_page))

        self._geo_cache: "OrderedDict[Tuple[str, str, str], Tuple[np.ndarray, str, int, float]]" = OrderedDict()
        self._grid_cache: "OrderedDict[Tuple[str, str, str], Tuple[np.ndarray, str, int, float]]" = OrderedDict()
        self._page_skeletons: Dict[Tuple[str, str], Dict[str, Tuple[str, float]]] = {}
        # (package, activity, tier) -> (alpha_succ, beta_fail, app_version, probe_counter, updated_at)
        self._route_cache: "OrderedDict[Tuple[str, str, str], Tuple[float, float, str, int, float]]" = OrderedDict()

        self._configure_wal_if_file_backed()
        self._init_schema()

    def _configure_wal_if_file_backed(self) -> None:
        try:
            rows = self.conn.execute("PRAGMA database_list").fetchall()
            is_file = any(str(r[1]) == "main" and str(r[2] or "").strip() != "" for r in rows)
            if is_file:
                self.conn.execute("PRAGMA journal_mode=WAL")
                self.conn.execute("PRAGMA synchronous=NORMAL")
                self.conn.execute("PRAGMA busy_timeout=1000")
        except Exception:
            pass

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS shell_geo_calibrations (
                device_id TEXT NOT NULL,
                package TEXT NOT NULL,
                orientation_bucket TEXT NOT NULL,
                app_version TEXT NOT NULL DEFAULT '',
                matrix_blob BLOB NOT NULL,
                sample_count INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL,
                PRIMARY KEY (device_id, package, orientation_bucket)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS shell_geo_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                package TEXT NOT NULL,
                orientation_bucket TEXT NOT NULL,
                app_version TEXT NOT NULL DEFAULT '',
                pred_x REAL NOT NULL,
                pred_y REAL NOT NULL,
                true_x REAL NOT NULL,
                true_y REAL NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                created_at REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_shell_geo_samples_key
            ON shell_geo_samples (device_id, package, orientation_bucket, app_version, id)
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS shell_grid_weights (
                package TEXT NOT NULL,
                activity TEXT NOT NULL,
                skeleton_hash TEXT NOT NULL,
                app_version TEXT NOT NULL DEFAULT '',
                weights_blob BLOB NOT NULL,
                update_count INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL,
                PRIMARY KEY (package, activity, skeleton_hash)
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_shell_grid_page_time
            ON shell_grid_weights (package, activity, updated_at)
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS shell_route_stats (
                package TEXT NOT NULL,
                activity TEXT NOT NULL,
                tier TEXT NOT NULL,
                app_version TEXT NOT NULL DEFAULT '',
                alpha_succ REAL NOT NULL DEFAULT 1.0,
                beta_fail REAL NOT NULL DEFAULT 1.0,
                probe_counter INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL,
                PRIMARY KEY (package, activity, tier)
            )
            """
        )
        self.conn.commit()

    def decay_factor(self, age_s: float) -> float:
        if self.half_life_days <= 0.0:
            return 1.0
        half_life_s = self.half_life_days * 86400.0
        return float(0.5 ** (max(0.0, float(age_s)) / half_life_s))

    def _put_geo_cache(
        self,
        key: Tuple[str, str, str],
        val: Tuple[np.ndarray, str, int, float],
    ) -> None:
        self._geo_cache[key] = (val[0].copy(), val[1], val[2], val[3])
        self._geo_cache.move_to_end(key)
        while len(self._geo_cache) > self.max_cache:
            self._geo_cache.popitem(last=False)

    def _put_grid_cache(
        self,
        key: Tuple[str, str, str],
        val: Tuple[np.ndarray, str, int, float],
    ) -> None:
        self._grid_cache[key] = (val[0].copy(), val[1], val[2], val[3])
        self._grid_cache.move_to_end(key)
        while len(self._grid_cache) > self.max_cache:
            self._grid_cache.popitem(last=False)

    def get_geo_record(
        self,
        device_id: str,
        package: str,
        orientation_bucket: str,
    ) -> Optional[Tuple[np.ndarray, str, int, float]]:
        key = (device_id, package, orientation_bucket)
        if key in self._geo_cache:
            self._geo_cache.move_to_end(key)
            mat, ver, cnt, ts = self._geo_cache[key]
            return mat.copy(), ver, cnt, ts

        row = self.conn.execute(
            """
            SELECT matrix_blob, app_version, sample_count, updated_at
            FROM shell_geo_calibrations
            WHERE device_id=? AND package=? AND orientation_bucket=?
            """,
            key,
        ).fetchone()
        if row is None:
            return None
        mat = np.frombuffer(row[0], dtype=np.float64).reshape((2, 3)).copy()
        rec = (mat, str(row[1] or ""), int(row[2]), float(row[3]))
        self._put_geo_cache(key, rec)
        return mat.copy(), rec[1], rec[2], rec[3]

    def save_geo_sample_and_fetch(
        self,
        device_id: str,
        package: str,
        orientation_bucket: str,
        effective_version: str,
        pred_x: float,
        pred_y: float,
        true_x: float,
        true_y: float,
        weight: float,
        now: float,
        purge_other_versions: bool = False,
    ) -> List[Tuple[float, float, float, float, float, float]]:
        cur = self.conn.cursor()
        if purge_other_versions:
            cur.execute(
                """
                DELETE FROM shell_geo_samples
                WHERE device_id=? AND package=? AND orientation_bucket=? AND app_version != ?
                """,
                (device_id, package, orientation_bucket, effective_version),
            )
        cur.execute(
            """
            INSERT INTO shell_geo_samples
            (device_id, package, orientation_bucket, app_version, pred_x, pred_y, true_x, true_y, weight, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (device_id, package, orientation_bucket, effective_version, pred_x, pred_y, true_x, true_y, weight, now),
        )
        cur.execute(
            """
            DELETE FROM shell_geo_samples
            WHERE device_id=? AND package=? AND orientation_bucket=? AND app_version=?
              AND id NOT IN (
                SELECT id FROM shell_geo_samples
                WHERE device_id=? AND package=? AND orientation_bucket=? AND app_version=?
                ORDER BY id DESC LIMIT ?
              )
            """,
            (
                device_id, package, orientation_bucket, effective_version,
                device_id, package, orientation_bucket, effective_version,
                self.max_geo_samples,
            ),
        )
        rows = cur.execute(
            """
            SELECT pred_x, pred_y, true_x, true_y, weight, created_at
            FROM shell_geo_samples
            WHERE device_id=? AND package=? AND orientation_bucket=? AND app_version=?
            ORDER BY id ASC
            """,
            (device_id, package, orientation_bucket, effective_version),
        ).fetchall()
        return [(float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])) for r in rows]

    def commit_geo_calibration(
        self,
        device_id: str,
        package: str,
        orientation_bucket: str,
        app_version: str,
        matrix: np.ndarray,
        sample_count: int,
        now: float,
    ) -> None:
        mat64 = np.asarray(matrix, dtype=np.float64).reshape((2, 3))
        self.conn.execute(
            """
            INSERT INTO shell_geo_calibrations
            (device_id, package, orientation_bucket, app_version, matrix_blob, sample_count, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(device_id, package, orientation_bucket) DO UPDATE SET
                app_version=excluded.app_version,
                matrix_blob=excluded.matrix_blob,
                sample_count=excluded.sample_count,
                updated_at=excluded.updated_at
            """,
            (device_id, package, orientation_bucket, app_version, mat64.tobytes(), int(sample_count), float(now)),
        )
        self.conn.commit()
        self._put_geo_cache((device_id, package, orientation_bucket), (mat64, app_version, int(sample_count), float(now)))

    def list_page_skeletons(self, package: str, activity: str) -> Dict[str, Tuple[str, float]]:
        page_key = (package, activity)
        if page_key not in self._page_skeletons:
            rows = self.conn.execute(
                """
                SELECT skeleton_hash, app_version, updated_at
                FROM shell_grid_weights
                WHERE package=? AND activity=?
                """,
                page_key,
            ).fetchall()
            self._page_skeletons[page_key] = {
                str(r[0]): (str(r[1] or ""), float(r[2])) for r in rows
            }
        return dict(self._page_skeletons[page_key])

    def get_grid_record(
        self,
        package: str,
        activity: str,
        skeleton_hash: str,
        rows: int = 24,
        cols: int = 16,
    ) -> Optional[Tuple[np.ndarray, str, int, float]]:
        key = (package, activity, skeleton_hash)
        if key in self._grid_cache:
            self._grid_cache.move_to_end(key)
            w, ver, cnt, ts = self._grid_cache[key]
            return w.copy(), ver, cnt, ts

        row = self.conn.execute(
            """
            SELECT weights_blob, app_version, update_count, updated_at
            FROM shell_grid_weights
            WHERE package=? AND activity=? AND skeleton_hash=?
            """,
            key,
        ).fetchone()
        if row is None:
            return None
        grid = np.frombuffer(row[0], dtype=np.float32).reshape((rows, cols)).copy()
        rec = (grid, str(row[1] or ""), int(row[2]), float(row[3]))
        self._put_grid_cache(key, rec)
        return grid.copy(), rec[1], rec[2], rec[3]

    def upsert_grid_record(
        self,
        package: str,
        activity: str,
        skeleton_hash: str,
        app_version: str,
        grid: np.ndarray,
        update_count: int,
        now: float,
    ) -> None:
        arr32 = np.asarray(grid, dtype=np.float32)
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO shell_grid_weights
            (package, activity, skeleton_hash, app_version, weights_blob, update_count, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(package, activity, skeleton_hash) DO UPDATE SET
                app_version=excluded.app_version,
                weights_blob=excluded.weights_blob,
                update_count=excluded.update_count,
                updated_at=excluded.updated_at
            """,
            (package, activity, skeleton_hash, app_version, arr32.tobytes(), int(update_count), float(now)),
        )

        # Prune oldest grids for this (package, activity) beyond max_grid_per_page
        stale_rows = cur.execute(
            """
            SELECT skeleton_hash FROM shell_grid_weights
            WHERE package=? AND activity=?
            ORDER BY updated_at DESC
            LIMIT -1 OFFSET ?
            """,
            (package, activity, self.max_grid_per_page),
        ).fetchall()
        pruned_hashes = [str(r[0]) for r in stale_rows]
        if pruned_hashes:
            placeholders = ",".join("?" for _ in pruned_hashes)
            cur.execute(
                f"DELETE FROM shell_grid_weights WHERE package=? AND activity=? AND skeleton_hash IN ({placeholders})",
                (package, activity, *pruned_hashes),
            )
        self.conn.commit()

        self._put_grid_cache((package, activity, skeleton_hash), (arr32, app_version, int(update_count), float(now)))
        page_key = (package, activity)
        if page_key not in self._page_skeletons:
            self._page_skeletons[page_key] = {}
        self._page_skeletons[page_key][skeleton_hash] = (app_version, float(now))
        for h in pruned_hashes:
            self._grid_cache.pop((package, activity, h), None)
            self._page_skeletons[page_key].pop(h, None)

    def list_geo_records(self, package: Optional[str] = None) -> List[Dict[str, Any]]:
        if package is None:
            rows = self.conn.execute(
                """
                SELECT device_id, package, orientation_bucket, app_version, sample_count, updated_at
                FROM shell_geo_calibrations
                ORDER BY updated_at DESC
                """
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT device_id, package, orientation_bucket, app_version, sample_count, updated_at
                FROM shell_geo_calibrations
                WHERE package=?
                ORDER BY updated_at DESC
                """,
                (package,),
            ).fetchall()
        return [
            {
                "device_id": str(r[0]),
                "package": str(r[1]),
                "orientation_bucket": str(r[2]),
                "app_version": str(r[3] or ""),
                "sample_count": int(r[4]),
                "updated_at": float(r[5]),
            }
            for r in rows
        ]

    def list_grid_summary(self, package: Optional[str] = None) -> List[Dict[str, Any]]:
        if package is None:
            rows = self.conn.execute(
                """
                SELECT package, activity, skeleton_hash, app_version, update_count, updated_at
                FROM shell_grid_weights
                ORDER BY updated_at DESC
                """
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT package, activity, skeleton_hash, app_version, update_count, updated_at
                FROM shell_grid_weights
                WHERE package=?
                ORDER BY updated_at DESC
                """,
                (package,),
            ).fetchall()
        return [
            {
                "package": str(r[0]),
                "activity": str(r[1]),
                "skeleton_hash": str(r[2]),
                "app_version": str(r[3] or ""),
                "update_count": int(r[4]),
                "updated_at": float(r[5]),
            }
            for r in rows
        ]

    def reset_memory(self, package: Optional[str] = None) -> Dict[str, int]:
        cur = self.conn.cursor()
        if package is None:
            cur.execute("DELETE FROM shell_geo_calibrations")
            geo_deleted = cur.rowcount
            cur.execute("DELETE FROM shell_geo_samples")
            samples_deleted = cur.rowcount
            cur.execute("DELETE FROM shell_grid_weights")
            grid_deleted = cur.rowcount
            cur.execute("DELETE FROM shell_route_stats")
            route_deleted = cur.rowcount
            self.conn.commit()
            self._geo_cache.clear()
            self._grid_cache.clear()
            self._page_skeletons.clear()
            self._route_cache.clear()
        else:
            cur.execute("DELETE FROM shell_geo_calibrations WHERE package=?", (package,))
            geo_deleted = cur.rowcount
            cur.execute("DELETE FROM shell_geo_samples WHERE package=?", (package,))
            samples_deleted = cur.rowcount
            cur.execute("DELETE FROM shell_grid_weights WHERE package=?", (package,))
            grid_deleted = cur.rowcount
            cur.execute("DELETE FROM shell_route_stats WHERE package=?", (package,))
            route_deleted = cur.rowcount
            self.conn.commit()
            for k in [k for k in self._route_cache if k[0] == package]:
                self._route_cache.pop(k, None)
            for k in [k for k in self._geo_cache if k[1] == package]:
                self._geo_cache.pop(k, None)
            for k in [k for k in self._grid_cache if k[0] == package]:
                self._grid_cache.pop(k, None)
            for k in [k for k in self._page_skeletons if k[0] == package]:
                self._page_skeletons.pop(k, None)

        return {
            "geo_calibrations": max(0, int(geo_deleted)),
            "geo_samples": max(0, int(samples_deleted)),
            "grid_weights": max(0, int(grid_deleted)),
            "route_stats": max(0, int(route_deleted)),
        }

    # ------------------------------------------------------------------ route stats
    def _put_route_cache(self, key: Tuple[str, str, str], val: Tuple[float, float, str, int, float]) -> None:
        self._route_cache[key] = val
        self._route_cache.move_to_end(key)
        while len(self._route_cache) > self.max_cache:
            self._route_cache.popitem(last=False)

    def get_route_record(
        self, package: str, activity: str, tier: str
    ) -> Optional[Tuple[float, float, str, int, float]]:
        """Return (alpha_succ, beta_fail, app_version, probe_counter, updated_at) or None."""
        key = (package, activity, tier)
        if key in self._route_cache:
            self._route_cache.move_to_end(key)
            return self._route_cache[key]
        row = self.conn.execute(
            """
            SELECT alpha_succ, beta_fail, app_version, probe_counter, updated_at
            FROM shell_route_stats WHERE package=? AND activity=? AND tier=?
            """,
            key,
        ).fetchone()
        if row is None:
            return None
        rec = (float(row[0]), float(row[1]), str(row[2] or ""), int(row[3]), float(row[4]))
        self._put_route_cache(key, rec)
        return rec

    def upsert_route_record(
        self,
        package: str,
        activity: str,
        tier: str,
        app_version: str,
        alpha: float,
        beta: float,
        probe_counter: int,
        now: float,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO shell_route_stats
            (package, activity, tier, app_version, alpha_succ, beta_fail, probe_counter, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(package, activity, tier) DO UPDATE SET
                app_version=excluded.app_version,
                alpha_succ=excluded.alpha_succ,
                beta_fail=excluded.beta_fail,
                probe_counter=excluded.probe_counter,
                updated_at=excluded.updated_at
            """,
            (package, activity, tier, app_version, float(alpha), float(beta), int(probe_counter), float(now)),
        )
        self.conn.commit()
        self._put_route_cache(
            (package, activity, tier), (float(alpha), float(beta), app_version, int(probe_counter), float(now))
        )

    def update_route_probe_counter(self, package: str, activity: str, tier: str, probe_counter: int) -> None:
        """Update ONLY probe_counter; updated_at is intentionally left untouched."""
        self.conn.execute(
            "UPDATE shell_route_stats SET probe_counter=? WHERE package=? AND activity=? AND tier=?",
            (int(probe_counter), package, activity, tier),
        )
        self.conn.commit()
        key = (package, activity, tier)
        cached = self._route_cache.get(key)
        if cached is not None:
            self._route_cache[key] = (cached[0], cached[1], cached[2], int(probe_counter), cached[4])

    def list_route_summary(self, package: Optional[str] = None) -> List[Dict[str, Any]]:
        sql = (
            "SELECT package, activity, tier, app_version, alpha_succ, beta_fail, probe_counter, updated_at "
            "FROM shell_route_stats"
        )
        if package is None:
            rows = self.conn.execute(sql + " ORDER BY updated_at DESC").fetchall()
        else:
            rows = self.conn.execute(sql + " WHERE package=? ORDER BY updated_at DESC", (package,)).fetchall()
        return [
            {
                "package": str(r[0]),
                "activity": str(r[1]),
                "tier": str(r[2]),
                "app_version": str(r[3] or ""),
                "alpha_succ": float(r[4]),
                "beta_fail": float(r[5]),
                "probe_counter": int(r[6]),
                "updated_at": float(r[7]),
            }
            for r in rows
        ]

    # ------------------------------------------------------------------ snapshot IO
    def export_snapshot(self, package: Optional[str] = None) -> Dict[str, Any]:
        where = "" if package is None else " WHERE package=?"
        args: Tuple[Any, ...] = () if package is None else (package,)
        q = self.conn.execute

        geo = [
            {
                "device_id": str(r[0]),
                "package": str(r[1]),
                "orientation_bucket": str(r[2]),
                "app_version": str(r[3] or ""),
                "matrix": [float(v) for v in np.frombuffer(r[4], dtype=np.float64).tolist()],
                "sample_count": int(r[5]),
                "updated_at": float(r[6]),
            }
            for r in q(
                "SELECT device_id, package, orientation_bucket, app_version, matrix_blob, sample_count, updated_at "
                "FROM shell_geo_calibrations" + where + " ORDER BY device_id, package, orientation_bucket",
                args,
            ).fetchall()
        ]
        samples = [
            {
                "device_id": str(r[0]),
                "package": str(r[1]),
                "orientation_bucket": str(r[2]),
                "app_version": str(r[3] or ""),
                "pred_x": float(r[4]),
                "pred_y": float(r[5]),
                "true_x": float(r[6]),
                "true_y": float(r[7]),
                "weight": float(r[8]),
                "created_at": float(r[9]),
            }
            for r in q(
                "SELECT device_id, package, orientation_bucket, app_version, pred_x, pred_y, true_x, true_y, "
                "weight, created_at FROM shell_geo_samples" + where + " ORDER BY id ASC",
                args,
            ).fetchall()
        ]
        grids = [
            {
                "package": str(r[0]),
                "activity": str(r[1]),
                "skeleton_hash": str(r[2]),
                "app_version": str(r[3] or ""),
                "weights": [float(v) for v in np.frombuffer(r[4], dtype=np.float32).tolist()],
                "update_count": int(r[5]),
                "updated_at": float(r[6]),
            }
            for r in q(
                "SELECT package, activity, skeleton_hash, app_version, weights_blob, update_count, updated_at "
                "FROM shell_grid_weights" + where + " ORDER BY package, activity, skeleton_hash",
                args,
            ).fetchall()
        ]
        routes = self.list_route_summary(package)
        routes.reverse()
        return {
            "schema_version": 1,
            "geo_calibrations": geo,
            "geo_samples": samples,
            "grid_weights": grids,
            "route_stats": routes,
        }

    def import_snapshot(self, sanitized: Dict[str, Any], commit: bool = True) -> Dict[str, int]:
        """Import an already validated/sanitized snapshot in ONE transaction (or caller SAVEPOINT)."""
        geo = list(sanitized.get("geo_calibrations", []))
        samples = list(sanitized.get("geo_samples", []))
        grids = list(sanitized.get("grid_weights", []))
        routes = list(sanitized.get("route_stats", []))
        cur = self.conn.cursor()
        try:
            geo_keys = {(g["device_id"], g["package"], g["orientation_bucket"]) for g in geo}
            geo_keys |= {(s["device_id"], s["package"], s["orientation_bucket"]) for s in samples}
            for k in geo_keys:
                cur.execute(
                    "DELETE FROM shell_geo_samples WHERE device_id=? AND package=? AND orientation_bucket=?", k
                )
            for g in geo:
                mat = np.asarray(g["matrix"], dtype=np.float64).reshape((2, 3))
                cur.execute(
                    """
                    INSERT INTO shell_geo_calibrations
                    (device_id, package, orientation_bucket, app_version, matrix_blob, sample_count, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(device_id, package, orientation_bucket) DO UPDATE SET
                        app_version=excluded.app_version, matrix_blob=excluded.matrix_blob,
                        sample_count=excluded.sample_count, updated_at=excluded.updated_at
                    """,
                    (
                        g["device_id"], g["package"], g["orientation_bucket"], g.get("app_version", ""),
                        mat.tobytes(), int(g["sample_count"]), float(g["updated_at"]),
                    ),
                )
            for s in samples:
                cur.execute(
                    """
                    INSERT INTO shell_geo_samples
                    (device_id, package, orientation_bucket, app_version, pred_x, pred_y, true_x, true_y, weight, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        s["device_id"], s["package"], s["orientation_bucket"], s.get("app_version", ""),
                        float(s["pred_x"]), float(s["pred_y"]), float(s["true_x"]), float(s["true_y"]),
                        float(s["weight"]), float(s["created_at"]),
                    ),
                )
            for w in grids:
                arr = np.asarray(w["weights"], dtype=np.float32)
                cur.execute(
                    """
                    INSERT INTO shell_grid_weights
                    (package, activity, skeleton_hash, app_version, weights_blob, update_count, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(package, activity, skeleton_hash) DO UPDATE SET
                        app_version=excluded.app_version, weights_blob=excluded.weights_blob,
                        update_count=excluded.update_count, updated_at=excluded.updated_at
                    """,
                    (
                        w["package"], w["activity"], w["skeleton_hash"], w.get("app_version", ""),
                        arr.tobytes(), int(w["update_count"]), float(w["updated_at"]),
                    ),
                )
            for r in routes:
                cur.execute(
                    """
                    INSERT INTO shell_route_stats
                    (package, activity, tier, app_version, alpha_succ, beta_fail, probe_counter, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(package, activity, tier) DO UPDATE SET
                        app_version=excluded.app_version, alpha_succ=excluded.alpha_succ,
                        beta_fail=excluded.beta_fail, probe_counter=excluded.probe_counter,
                        updated_at=excluded.updated_at
                    """,
                    (
                        r["package"], r["activity"], r["tier"], r.get("app_version", ""),
                        float(r["alpha_succ"]), float(r["beta_fail"]), int(r["probe_counter"]), float(r["updated_at"]),
                    ),
                )
            if commit:
                self.conn.commit()
        except Exception:
            if commit:
                self.conn.rollback()
            raise
        finally:
            self._geo_cache.clear()
            self._grid_cache.clear()
            self._page_skeletons.clear()
            self._route_cache.clear()
        return {
            "geo_calibrations": len(geo),
            "geo_samples": len(samples),
            "grid_weights": len(grids),
            "route_stats": len(routes),
        }

    def close(self) -> None:
        if self._owns_conn:
            self.conn.close()
