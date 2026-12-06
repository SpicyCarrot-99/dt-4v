"""L1 SQLite UI Transition Graph (UTG), YAML flow loader, and Local-ROI-only Anchor Matcher."""
from __future__ import annotations

import base64
import json
import math
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from src.common.coords import NormBox, NormPoint, backproject_local_to_global, crop_image_by_norm_box
from src.common.imaging import hamming_distance, masked_hamming_ratio
from src.shell.stats import edge_route_lcb, time_decay_factor


@dataclass
class UTGEdge:
    edge_id: int
    src_state_id: int
    intent_key: str
    action: str
    norm_xy: Optional[NormPoint]
    anchor_roi: Optional[NormBox]
    anchor_text: str
    dst_state_id: Optional[int]
    confidence: float
    hit_count: int
    fail_count: int
    edge_class: str = "STATIC_NAV"
    is_mse: bool = False
    slot_schema: Optional[str] = None
    succ_decayed: float = 0.0
    fail_decayed: float = 0.0
    wilson95_lcb: float = 0.0
    beta_lcb90: float = 0.0
    updated_at: float = 0.0


class SQLiteUTG:
    """SQLite-backed UI State Transition Graph: (package, activity, 64-bit pHash)."""

    def __init__(self, db_path: str = "dt4v_utg.db") -> None:
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS states (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                package TEXT NOT NULL,
                activity TEXT NOT NULL,
                phash TEXT NOT NULL,
                created_at REAL NOT NULL,
                UNIQUE(package, activity, phash)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                src_state_id INTEGER NOT NULL,
                intent_key TEXT NOT NULL,
                action TEXT NOT NULL,
                norm_x REAL,
                norm_y REAL,
                roi_json TEXT,
                anchor_text TEXT DEFAULT '',
                dst_state_id INTEGER,
                confidence REAL DEFAULT 1.0,
                hit_count INTEGER DEFAULT 1,
                fail_count INTEGER DEFAULT 0,
                updated_at REAL NOT NULL,
                UNIQUE(src_state_id, intent_key)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS skill_cards (
                skill_id TEXT PRIMARY KEY,
                package TEXT NOT NULL,
                activity TEXT NOT NULL DEFAULT '',
                intent_pattern TEXT NOT NULL,
                preconditions_json TEXT NOT NULL DEFAULT '{}',
                tips_json TEXT NOT NULL DEFAULT '[]',
                fgse_passed INTEGER NOT NULL DEFAULT 0,
                falsified_count INTEGER NOT NULL DEFAULT 0,
                support_sessions INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS skill_steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                skill_id TEXT NOT NULL,
                step_idx INTEGER NOT NULL,
                action TEXT NOT NULL,
                slot_schema TEXT,
                param_type TEXT NOT NULL DEFAULT 'STATIC',
                is_mse INTEGER NOT NULL DEFAULT 0,
                fallback_hint TEXT NOT NULL DEFAULT '',
                UNIQUE(skill_id, step_idx)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS trace_staging (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                step_idx INTEGER NOT NULL,
                package TEXT NOT NULL,
                activity TEXT NOT NULL DEFAULT '',
                intent_key TEXT NOT NULL,
                action TEXT NOT NULL,
                layer_used TEXT NOT NULL,
                success INTEGER NOT NULL,
                state_changed INTEGER NOT NULL,
                params_json TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL
            )
            """
        )
        self._migrate_schema(cur)
        self.conn.commit()

    def _migrate_schema(self, cur: sqlite3.Cursor) -> None:
        state_cols = {r["name"] for r in cur.execute("PRAGMA table_info(states)").fetchall()}
        for col, ddl in (
            ("mask_static_384", "BLOB"),
            ("grid_sig_384", "BLOB"),
            ("wgrid_quant", "BLOB"),
            ("last_active_ts", "REAL DEFAULT 0.0"),
            ("is_active", "INTEGER DEFAULT 1"),
        ):
            if col not in state_cols:
                cur.execute(f"ALTER TABLE states ADD COLUMN {col} {ddl}")

        edge_cols = {r["name"] for r in cur.execute("PRAGMA table_info(edges)").fetchall()}
        for col, ddl in (
            ("edge_class", "TEXT DEFAULT 'STATIC_NAV'"),
            ("is_mse", "INTEGER DEFAULT 0"),
            ("slot_schema", "TEXT"),
            ("succ_decayed", "REAL DEFAULT 0.0"),
            ("fail_decayed", "REAL DEFAULT 0.0"),
            ("wilson95_lcb", "REAL DEFAULT 0.0"),
            ("beta_lcb90", "REAL DEFAULT 0.0"),
        ):
            if col not in edge_cols:
                cur.execute(f"ALTER TABLE edges ADD COLUMN {col} {ddl}")

    def close(self) -> None:
        self.conn.close()

    def upsert_state(
        self,
        package: str,
        activity: str,
        phash: int,
        grid_sig_384: Optional[bytes] = None,
        mask_static_384: Optional[bytes] = None,
        wgrid_quant: Optional[bytes] = None,
        is_active: int = 1,
    ) -> int:
        phash_hex = f"{int(phash):016x}"
        now = time.time()
        cur = self.conn.cursor()
        cur.execute(
            "SELECT id FROM states WHERE package=? AND activity=? AND phash=?",
            (package, activity, phash_hex),
        )
        row = cur.fetchone()
        if row:
            sid = int(row["id"])
            cur.execute(
                """
                UPDATE states SET
                    grid_sig_384=COALESCE(?, grid_sig_384),
                    mask_static_384=COALESCE(?, mask_static_384),
                    wgrid_quant=COALESCE(?, wgrid_quant),
                    last_active_ts=?,
                    is_active=?
                WHERE id=?
                """,
                (grid_sig_384, mask_static_384, wgrid_quant, now, int(is_active), sid),
            )
            self.conn.commit()
            return sid
        cur.execute(
            """
            INSERT INTO states (package, activity, phash, created_at, grid_sig_384, mask_static_384, wgrid_quant, last_active_ts, is_active)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (package, activity, phash_hex, now, grid_sig_384, mask_static_384, wgrid_quant, now, int(is_active)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def match_state_detailed(
        self,
        package: str,
        activity: str,
        phash: int,
        max_hamming: int = 6,
        grid_sig_384: Optional[bytes] = None,
        max_masked_dist: float = 0.0625,
    ) -> Optional[Tuple[int, float, int]]:
        """Return (state_id, d_masked, phash_dist) using 384-bit masked Hamming when available, else pHash64."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT id, phash, grid_sig_384, mask_static_384 FROM states WHERE package=? AND activity=?",
            (package, activity),
        )
        rows = cur.fetchall()
        if not rows:
            cur.execute("SELECT id, phash, grid_sig_384, mask_static_384 FROM states WHERE package=?", (package,))
            rows = cur.fetchall()

        best_masked: Optional[Tuple[int, float, int]] = None
        best_phash: Optional[Tuple[int, float, int]] = None
        valid_query_sig = isinstance(grid_sig_384, (bytes, bytearray)) and len(grid_sig_384) == 48

        for r in rows:
            pdist = hamming_distance(phash, int(r["phash"], 16))
            row_sig = r["grid_sig_384"]
            row_mask = r["mask_static_384"]
            if valid_query_sig and isinstance(row_sig, (bytes, bytearray)) and len(row_sig) == 48:
                mask_arg = bytes(row_mask) if isinstance(row_mask, (bytes, bytearray)) and len(row_mask) == 48 else None
                try:
                    d_masked = masked_hamming_ratio(bytes(grid_sig_384), bytes(row_sig), mask_arg)
                    if d_masked <= max_masked_dist:
                        if best_masked is None or d_masked < best_masked[1]:
                            best_masked = (int(r["id"]), d_masked, pdist)
                except ValueError:
                    pass
            if pdist <= max_hamming:
                if best_phash is None or pdist < best_phash[2]:
                    best_phash = (int(r["id"]), pdist / 64.0, pdist)

        return best_masked if best_masked is not None else best_phash

    def match_state(
        self,
        package: str,
        activity: str,
        phash: int,
        max_hamming: int = 6,
        grid_sig_384: Optional[bytes] = None,
        max_masked_dist: float = 0.0625,
    ) -> Optional[Tuple[int, int]]:
        """Return (state_id, hamming_dist) for closest matching state."""
        res = self.match_state_detailed(
            package,
            activity,
            phash,
            max_hamming=max_hamming,
            grid_sig_384=grid_sig_384,
            max_masked_dist=max_masked_dist,
        )
        return (res[0], res[2]) if res is not None else None

    def upsert_edge(
        self,
        src_state_id: int,
        intent_key: str,
        action: str,
        norm_xy: Optional[NormPoint],
        anchor_roi: Optional[NormBox] = None,
        anchor_text: str = "",
        dst_state_id: Optional[int] = None,
        confidence: float = 1.0,
    ) -> int:
        roi_str = (
            json.dumps([anchor_roi.x1, anchor_roi.y1, anchor_roi.x2, anchor_roi.y2])
            if anchor_roi is not None
            else None
        )
        nx = norm_xy.x if norm_xy is not None else None
        ny = norm_xy.y if norm_xy is not None else None
        now = time.time()
        _, w95, b90 = edge_route_lcb(1.0, 0.0)
        cur = self.conn.cursor()
        existing = cur.execute(
            "SELECT succ_decayed, fail_decayed, updated_at FROM edges WHERE src_state_id=? AND intent_key=?",
            (src_state_id, intent_key),
        ).fetchone()
        if existing:
            age_days = max(0.0, (now - float(existing["updated_at"])) / 86400.0)
            decay = time_decay_factor(age_days, 14.0)
            s_dec = float(existing["succ_decayed"] or 0.0) * decay + 1.0
            f_dec = float(existing["fail_decayed"] or 0.0) * decay
            _, w95, b90 = edge_route_lcb(s_dec, f_dec)
        else:
            s_dec, f_dec = 1.0, 0.0
        cur.execute(
            """
            INSERT INTO edges (src_state_id, intent_key, action, norm_x, norm_y, roi_json, anchor_text, dst_state_id, confidence, hit_count, fail_count, updated_at, succ_decayed, fail_decayed, wilson95_lcb, beta_lcb90)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, ?, ?, ?, ?, ?)
            ON CONFLICT(src_state_id, intent_key) DO UPDATE SET
                action=excluded.action,
                norm_x=excluded.norm_x,
                norm_y=excluded.norm_y,
                roi_json=COALESCE(excluded.roi_json, edges.roi_json),
                anchor_text=CASE WHEN excluded.anchor_text != '' THEN excluded.anchor_text ELSE edges.anchor_text END,
                dst_state_id=COALESCE(excluded.dst_state_id, edges.dst_state_id),
                confidence=excluded.confidence,
                hit_count=edges.hit_count + 1,
                fail_count=0,
                updated_at=excluded.updated_at,
                succ_decayed=excluded.succ_decayed,
                fail_decayed=excluded.fail_decayed,
                wilson95_lcb=excluded.wilson95_lcb,
                beta_lcb90=excluded.beta_lcb90
            """,
            (src_state_id, intent_key, action, nx, ny, roi_str, anchor_text, dst_state_id, confidence, now, s_dec, f_dec, w95, b90),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def _update_edge_decay(self, src_state_id: int, intent_key: str, success: bool) -> None:
        now = time.time()
        cur = self.conn.cursor()
        row = cur.execute(
            "SELECT succ_decayed, fail_decayed, updated_at FROM edges WHERE src_state_id=? AND intent_key=?",
            (src_state_id, intent_key),
        ).fetchone()
        if not row:
            return
        age_days = max(0.0, (now - float(row["updated_at"])) / 86400.0)
        decay = time_decay_factor(age_days, 14.0)
        s_dec = float(row["succ_decayed"] or 0.0) * decay + (1.0 if success else 0.0)
        f_dec = float(row["fail_decayed"] or 0.0) * decay + (0.0 if success else 1.0)
        _, w95, b90 = edge_route_lcb(s_dec, f_dec)
        if success:
            cur.execute(
                "UPDATE edges SET fail_count=0, hit_count=hit_count+1, updated_at=?, "
                "succ_decayed=?, fail_decayed=?, wilson95_lcb=?, beta_lcb90=? "
                "WHERE src_state_id=? AND intent_key=?",
                (now, s_dec, f_dec, w95, b90, src_state_id, intent_key),
            )
        else:
            cur.execute(
                "UPDATE edges SET fail_count=fail_count+1, confidence=MAX(0.1, confidence*0.7), updated_at=?, "
                "succ_decayed=?, fail_decayed=?, wilson95_lcb=?, beta_lcb90=? "
                "WHERE src_state_id=? AND intent_key=?",
                (now, s_dec, f_dec, w95, b90, src_state_id, intent_key),
            )
        self.conn.commit()

    def record_edge_success(self, src_state_id: int, intent_key: str) -> None:
        self._update_edge_decay(src_state_id, intent_key, success=True)

    def record_edge_failure(self, src_state_id: int, intent_key: str) -> None:
        self._update_edge_decay(src_state_id, intent_key, success=False)

    def lookup_edge(
        self, src_state_id: int, intent_key: str, skip_demoted: bool = True
    ) -> Optional[UTGEdge]:
        cur = self.conn.cursor()
        cur.execute(
            "SELECT * FROM edges WHERE src_state_id=? AND intent_key=?",
            (src_state_id, intent_key),
        )
        row = cur.fetchone()
        if not row:
            return None
        if skip_demoted and int(row["fail_count"]) >= 3:
            return None
        pt = NormPoint(row["norm_x"], row["norm_y"]) if row["norm_x"] is not None else None
        roi = None
        if row["roi_json"]:
            vals = json.loads(row["roi_json"])
            roi = NormBox(vals[0], vals[1], vals[2], vals[3])
        return UTGEdge(
            edge_id=int(row["id"]),
            src_state_id=int(row["src_state_id"]),
            intent_key=str(row["intent_key"]),
            action=str(row["action"]),
            norm_xy=pt,
            anchor_roi=roi,
            anchor_text=str(row["anchor_text"] or ""),
            dst_state_id=int(row["dst_state_id"]) if row["dst_state_id"] is not None else None,
            confidence=float(row["confidence"]),
            hit_count=int(row["hit_count"]),
            fail_count=int(row["fail_count"]),
            edge_class=str(row["edge_class"] or "STATIC_NAV") if "edge_class" in row.keys() else "STATIC_NAV",
            is_mse=bool(row["is_mse"]) if "is_mse" in row.keys() else False,
            slot_schema=row["slot_schema"] if "slot_schema" in row.keys() else None,
            succ_decayed=float(row["succ_decayed"] or 0.0) if "succ_decayed" in row.keys() else 0.0,
            fail_decayed=float(row["fail_decayed"] or 0.0) if "fail_decayed" in row.keys() else 0.0,
            wilson95_lcb=float(row["wilson95_lcb"] or 0.0) if "wilson95_lcb" in row.keys() else 0.0,
            beta_lcb90=float(row["beta_lcb90"] or 0.0) if "beta_lcb90" in row.keys() else 0.0,
            updated_at=float(row["updated_at"] or 0.0) if "updated_at" in row.keys() else 0.0,
        )

    def record_trace_staging(
        self,
        session_id: str,
        step_idx: int,
        package: str,
        activity: str,
        intent_key: str,
        action: str,
        layer_used: str,
        success: bool,
        state_changed: bool,
        params: Optional[Dict[str, Any]] = None,
    ) -> int:
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO trace_staging (
                session_id, step_idx, package, activity, intent_key, action,
                layer_used, success, state_changed, params_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                int(step_idx),
                package,
                activity,
                intent_key,
                action,
                layer_used,
                1 if success else 0,
                1 if state_changed else 0,
                json.dumps(params or {}, ensure_ascii=False),
                time.time(),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def list_staging_traces(self, limit: int = 200) -> List[Dict[str, Any]]:
        cur = self.conn.cursor()
        rows = cur.execute(
            "SELECT * FROM trace_staging ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]

    def export_utg_snapshot(self, package: Optional[str] = None) -> Dict[str, Any]:
        """Export portable UTG snapshot (no local autoincrement IDs)."""
        cur = self.conn.cursor()
        if package:
            cur.execute(
                "SELECT id, package, activity, phash, created_at FROM states WHERE package=? ORDER BY id",
                (package,),
            )
        else:
            cur.execute("SELECT id, package, activity, phash, created_at FROM states ORDER BY id")
        state_rows = cur.fetchall()
        id_to_key: Dict[int, Tuple[str, str, str]] = {}
        states: List[Dict[str, Any]] = []
        for r in state_rows:
            key = (str(r["package"]), str(r["activity"]), str(r["phash"]))
            id_to_key[int(r["id"])] = key
            states.append(
                {
                    "package": key[0],
                    "activity": key[1],
                    "phash": key[2],
                    "created_at": float(r["created_at"]),
                }
            )

        if package:
            cur.execute(
                """
                SELECT e.*, s.package AS src_package, s.activity AS src_activity, s.phash AS src_phash
                FROM edges e
                JOIN states s ON e.src_state_id = s.id
                WHERE s.package = ?
                ORDER BY e.id
                """,
                (package,),
            )
        else:
            cur.execute(
                """
                SELECT e.*, s.package AS src_package, s.activity AS src_activity, s.phash AS src_phash
                FROM edges e
                JOIN states s ON e.src_state_id = s.id
                ORDER BY e.id
                """
            )
        edges: List[Dict[str, Any]] = []
        for r in cur.fetchall():
            dst_key = id_to_key.get(int(r["dst_state_id"])) if r["dst_state_id"] is not None else None
            if dst_key is None and r["dst_state_id"] is not None:
                drow = cur.execute(
                    "SELECT package, activity, phash FROM states WHERE id=?",
                    (int(r["dst_state_id"]),),
                ).fetchone()
                if drow:
                    dst_key = (str(drow["package"]), str(drow["activity"]), str(drow["phash"]))
            edges.append(
                {
                    "src_package": str(r["src_package"]),
                    "src_activity": str(r["src_activity"]),
                    "src_phash": str(r["src_phash"]),
                    "dst_package": dst_key[0] if dst_key else None,
                    "dst_activity": dst_key[1] if dst_key else None,
                    "dst_phash": dst_key[2] if dst_key else None,
                    "intent_key": str(r["intent_key"]),
                    "action": str(r["action"]),
                    "norm_x": float(r["norm_x"]) if r["norm_x"] is not None else None,
                    "norm_y": float(r["norm_y"]) if r["norm_y"] is not None else None,
                    "roi_json": str(r["roi_json"]) if r["roi_json"] is not None else None,
                    "anchor_text": str(r["anchor_text"] or ""),
                    "confidence": float(r["confidence"]),
                    "hit_count": int(r["hit_count"]),
                    "fail_count": int(r["fail_count"]),
                    "updated_at": float(r["updated_at"]),
                }
            )
        return {"schema_version": 1, "states": states, "edges": edges}

    def merge_utg_snapshot(self, snapshot: Dict[str, Any]) -> Dict[str, int]:
        """Merge a portable UTG snapshot into this DB with strict validation."""
        if not isinstance(snapshot, dict) or snapshot.get("schema_version") != 1:
            raise ValueError("Invalid UTG snapshot: schema_version must be 1")
        states = snapshot.get("states", [])
        edges = snapshot.get("edges", [])
        if not isinstance(states, list) or not isinstance(edges, list):
            raise ValueError("Invalid UTG snapshot: states and edges must be lists")

        def _finite(val: Any, name: str) -> float:
            f = float(val)
            if not math.isfinite(f):
                raise ValueError(f"Non-finite value for {name}: {val}")
            return f

        cur = self.conn.cursor()
        key_to_id: Dict[Tuple[str, str, str], int] = {}
        states_added = 0
        edges_added = 0
        edges_merged = 0

        def _ensure_state(pkg: str, act: str, phash_hex: str, created_at: Optional[float] = None) -> int:
            nonlocal states_added
            pkg = pkg.strip()
            if not pkg:
                raise ValueError("Invalid UTG state: package must be non-empty")
            phash_hex = phash_hex.strip()
            try:
                int(phash_hex, 16)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid UTG state: phash must be hexadecimal, got {phash_hex!r}") from exc
            key = (pkg, act, phash_hex)
            if key in key_to_id:
                return key_to_id[key]
            row = cur.execute(
                "SELECT id FROM states WHERE package=? AND activity=? AND phash=?",
                key,
            ).fetchone()
            if row:
                sid = int(row["id"])
            else:
                ts = _finite(created_at, "created_at") if created_at is not None else time.time()
                cur.execute(
                    "INSERT INTO states (package, activity, phash, created_at) VALUES (?, ?, ?, ?)",
                    (pkg, act, phash_hex, ts),
                )
                sid = int(cur.lastrowid)
                states_added += 1
            key_to_id[key] = sid
            return sid

        for st in states:
            if not isinstance(st, dict):
                raise ValueError("State entry must be a dict")
            _ensure_state(
                str(st.get("package", "")),
                str(st.get("activity", "")),
                str(st.get("phash", "")),
                st.get("created_at"),
            )

        for ed in edges:
            if not isinstance(ed, dict):
                raise ValueError("Edge entry must be a dict")
            src_id = _ensure_state(
                str(ed.get("src_package", "")),
                str(ed.get("src_activity", "")),
                str(ed.get("src_phash", "")),
            )
            dst_id: Optional[int] = None
            if ed.get("dst_package") is not None and ed.get("dst_phash") is not None:
                dst_id = _ensure_state(
                    str(ed.get("dst_package", "")),
                    str(ed.get("dst_activity", "") or ""),
                    str(ed.get("dst_phash", "")),
                )
            intent_key = str(ed.get("intent_key", ""))
            action = str(ed.get("action", "tap"))
            nx = _finite(ed["norm_x"], "norm_x") if ed.get("norm_x") is not None else None
            ny = _finite(ed["norm_y"], "norm_y") if ed.get("norm_y") is not None else None
            if nx is not None and not (0.0 <= nx <= 1.0):
                raise ValueError(f"norm_x out of [0, 1]: {nx}")
            if ny is not None and not (0.0 <= ny <= 1.0):
                raise ValueError(f"norm_y out of [0, 1]: {ny}")
            conf = max(0.0, min(1.0, _finite(ed.get("confidence", 1.0), "confidence")))
            hits = max(1, int(_finite(ed.get("hit_count", 1), "hit_count")))
            fails = max(0, int(_finite(ed.get("fail_count", 0), "fail_count")))
            roi_json = ed.get("roi_json")
            if roi_json is not None:
                if not isinstance(roi_json, str):
                    raise ValueError("Invalid UTG edge: roi_json must be a JSON string")
                try:
                    roi_vals = json.loads(roi_json)
                except Exception as exc:
                    raise ValueError(f"Invalid UTG edge: malformed roi_json: {roi_json!r}") from exc
                if not isinstance(roi_vals, list) or len(roi_vals) != 4:
                    raise ValueError("Invalid UTG edge: roi_json must be a 4-element list")
                x1, y1, x2, y2 = (_finite(v, "roi_json") for v in roi_vals)
                if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                    raise ValueError(f"Invalid UTG edge: roi_json bounds out of range: {roi_vals}")
            anchor_text = str(ed.get("anchor_text", "") or "")
            updated_at = _finite(ed.get("updated_at", time.time()), "updated_at")

            existing = cur.execute(
                "SELECT * FROM edges WHERE src_state_id=? AND intent_key=?",
                (src_id, intent_key),
            ).fetchone()
            if existing is None:
                cur.execute(
                    """
                    INSERT INTO edges (
                        src_state_id, intent_key, action, norm_x, norm_y, roi_json,
                        anchor_text, dst_state_id, confidence, hit_count, fail_count, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (src_id, intent_key, action, nx, ny, roi_json, anchor_text, dst_id, conf, hits, fails, updated_at),
                )
                edges_added += 1
            else:
                old_hits = max(1, int(existing["hit_count"]))
                old_fails = max(0, int(existing["fail_count"]))
                old_conf = float(existing["confidence"])
                new_hits = old_hits + hits
                new_fails = old_fails + fails
                merged_conf = max(0.0, min(1.0, (old_conf * old_hits + conf * hits) / float(new_hits)))
                cur.execute(
                    """
                    UPDATE edges SET
                        action=?,
                        norm_x=COALESCE(?, norm_x),
                        norm_y=COALESCE(?, norm_y),
                        roi_json=COALESCE(?, roi_json),
                        anchor_text=CASE WHEN ? != '' THEN ? ELSE anchor_text END,
                        dst_state_id=COALESCE(?, dst_state_id),
                        confidence=?,
                        hit_count=?,
                        fail_count=?,
                        updated_at=MAX(updated_at, ?)
                    WHERE src_state_id=? AND intent_key=?
                    """,
                    (
                        action,
                        nx,
                        ny,
                        roi_json,
                        anchor_text,
                        anchor_text,
                        dst_id,
                        merged_conf,
                        new_hits,
                        new_fails,
                        updated_at,
                        src_id,
                        intent_key,
                    ),
                )
                edges_merged += 1

        self.conn.commit()
        return {"states_added": states_added, "edges_added": edges_added, "edges_merged": edges_merged}

    def get_utg_summary(self, package: Optional[str] = None) -> Dict[str, Any]:
        """Return summary statistics, top edges, and failure hotspots."""
        cur = self.conn.cursor()
        if package:
            state_count = int(cur.execute("SELECT COUNT(*) FROM states WHERE package=?", (package,)).fetchone()[0])
            edge_rows = cur.execute(
                """
                SELECT e.*, s.package, s.activity
                FROM edges e JOIN states s ON e.src_state_id = s.id
                WHERE s.package=?
                """,
                (package,),
            ).fetchall()
        else:
            state_count = int(cur.execute("SELECT COUNT(*) FROM states").fetchone()[0])
            edge_rows = cur.execute(
                """
                SELECT e.*, s.package, s.activity
                FROM edges e JOIN states s ON e.src_state_id = s.id
                """
            ).fetchall()

        pkgs = sorted({str(r["package"]) for r in edge_rows if r["package"]})
        if not pkgs and not package:
            pkgs = [str(r[0]) for r in cur.execute("SELECT DISTINCT package FROM states ORDER BY package").fetchall()]
        elif package and state_count > 0 and not pkgs:
            pkgs = [package]

        active_edges = sum(1 for r in edge_rows if int(r["fail_count"]) < 3)
        demoted_edges = sum(1 for r in edge_rows if int(r["fail_count"]) >= 3)

        top_sorted = sorted(
            edge_rows,
            key=lambda r: (int(r["hit_count"]), float(r["confidence"])),
            reverse=True,
        )[:10]
        top_edges = [
            {
                "package": str(r["package"]),
                "activity": str(r["activity"]),
                "intent_key": str(r["intent_key"]),
                "action": str(r["action"]),
                "hit_count": int(r["hit_count"]),
                "fail_count": int(r["fail_count"]),
                "confidence": round(float(r["confidence"]), 3),
            }
            for r in top_sorted
        ]

        hotspots = [
            {
                "package": str(r["package"]),
                "activity": str(r["activity"]),
                "intent_key": str(r["intent_key"]),
                "fail_count": int(r["fail_count"]),
                "confidence": round(float(r["confidence"]), 3),
            }
            for r in sorted(edge_rows, key=lambda r: int(r["fail_count"]), reverse=True)
            if int(r["fail_count"]) > 0
        ][:10]

        return {
            "state_count": state_count,
            "edge_count": len(edge_rows),
            "active_edges": active_edges,
            "demoted_edges": demoted_edges,
            "packages": pkgs,
            "top_edges": top_edges,
            "failure_hotspots": hotspots,
        }


class LocalROIAnchorMatcher:
    """Visual anchoring restricted strictly to local dirty/anchor ROI (no full-screen OCR)."""

    MAX_ROI_AREA = 0.85

    def __init__(self, ocr_engine: Optional[Any] = None) -> None:
        self._ocr = ocr_engine

    def _get_ocr(self) -> Any:
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            self._ocr = RapidOCR()
        return self._ocr

    def match_text_in_roi(
        self,
        frame: np.ndarray,
        roi: NormBox,
        target_text: str | List[str] | Tuple[str, ...],
    ) -> Optional[NormPoint]:
        if roi.area > self.MAX_ROI_AREA:
            raise ValueError(
                f"Full-screen OCR is forbidden in Track B L1 (ROI area={roi.area:.2f} > {self.MAX_ROI_AREA})."
            )
        candidates = [target_text] if isinstance(target_text, str) else list(target_text)
        candidates = [c.strip().lower() for c in candidates if str(c).strip()]
        if not candidates:
            return None

        crop, actual_roi = crop_image_by_norm_box(frame, roi)
        ch, cw = crop.shape[:2]
        ocr = self._get_ocr()
        result, _ = ocr(crop)
        if not result:
            return None
        for item in result:
            box, text, _ = item[0], str(item[1]), float(item[2])
            text_lower = text.strip().lower()
            if any(c in text_lower for c in candidates):
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                cx = sum(xs) / float(len(xs))
                cy = sum(ys) / float(len(ys))
                return backproject_local_to_global(NormPoint(cx / float(cw), cy / float(ch)), actual_roi)
        return None

    def match_icon_in_roi(
        self,
        frame: np.ndarray,
        roi: NormBox,
        template_bgr: np.ndarray,
        threshold: float = 0.85,
    ) -> Optional[NormPoint]:
        crop, actual_roi = crop_image_by_norm_box(frame, roi)
        ch, cw = crop.shape[:2]
        th, tw = template_bgr.shape[:2]
        if ch < th or cw < tw:
            return None
        res = cv2.matchTemplate(crop, template_bgr, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) < threshold:
            return None
        cx = max_loc[0] + tw * 0.5
        cy = max_loc[1] + th * 0.5
        return backproject_local_to_global(NormPoint(cx / float(cw), cy / float(ch)), actual_roi)


def load_flow_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data
