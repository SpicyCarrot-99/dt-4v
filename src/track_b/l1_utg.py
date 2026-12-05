"""L1 SQLite UI Transition Graph (UTG), YAML flow loader, and Local-ROI-only Anchor Matcher."""
from __future__ import annotations

import base64
import json
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from src.common.coords import NormBox, NormPoint, backproject_local_to_global, crop_image_by_norm_box
from src.common.imaging import hamming_distance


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
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def upsert_state(self, package: str, activity: str, phash: int) -> int:
        phash_hex = f"{int(phash):016x}"
        cur = self.conn.cursor()
        cur.execute(
            "SELECT id FROM states WHERE package=? AND activity=? AND phash=?",
            (package, activity, phash_hex),
        )
        row = cur.fetchone()
        if row:
            return int(row["id"])
        cur.execute(
            "INSERT INTO states (package, activity, phash, created_at) VALUES (?, ?, ?, ?)",
            (package, activity, phash_hex, time.time()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def match_state(
        self,
        package: str,
        activity: str,
        phash: int,
        max_hamming: int = 6,
    ) -> Optional[Tuple[int, int]]:
        """Return (state_id, hamming_dist) for closest matching state."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT id, phash FROM states WHERE package=? AND activity=?",
            (package, activity),
        )
        rows = cur.fetchall()
        if not rows:
            cur.execute("SELECT id, phash FROM states WHERE package=?", (package,))
            rows = cur.fetchall()

        best: Optional[Tuple[int, int]] = None
        for r in rows:
            dist = hamming_distance(phash, int(r["phash"], 16))
            if dist <= max_hamming and (best is None or dist < best[1]):
                best = (int(r["id"]), dist)
        return best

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
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO edges (src_state_id, intent_key, action, norm_x, norm_y, roi_json, anchor_text, dst_state_id, confidence, hit_count, fail_count, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, ?)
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
                updated_at=excluded.updated_at
            """,
            (src_state_id, intent_key, action, nx, ny, roi_str, anchor_text, dst_state_id, confidence, time.time()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def record_edge_success(self, src_state_id: int, intent_key: str) -> None:
        cur = self.conn.cursor()
        cur.execute(
            "UPDATE edges SET fail_count=0, hit_count=hit_count+1, updated_at=? WHERE src_state_id=? AND intent_key=?",
            (time.time(), src_state_id, intent_key),
        )
        self.conn.commit()

    def record_edge_failure(self, src_state_id: int, intent_key: str) -> None:
        cur = self.conn.cursor()
        cur.execute(
            "UPDATE edges SET fail_count=fail_count+1, confidence=MAX(0.1, confidence*0.7), updated_at=? "
            "WHERE src_state_id=? AND intent_key=?",
            (time.time(), src_state_id, intent_key),
        )
        self.conn.commit()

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
        )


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
