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
            self.conn.commit()
            self._geo_cache.clear()
            self._grid_cache.clear()
            self._page_skeletons.clear()
        else:
            cur.execute("DELETE FROM shell_geo_calibrations WHERE package=?", (package,))
            geo_deleted = cur.rowcount
            cur.execute("DELETE FROM shell_geo_samples WHERE package=?", (package,))
            samples_deleted = cur.rowcount
            cur.execute("DELETE FROM shell_grid_weights WHERE package=?", (package,))
            grid_deleted = cur.rowcount
            self.conn.commit()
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
        }

    def close(self) -> None:
        if self._owns_conn:
            self.conn.close()
