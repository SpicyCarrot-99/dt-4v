"""Tests for v2.3 UTG snapshot/merge, Base bundle export/merge, and tree summary."""
from __future__ import annotations

import json
import os
import tempfile

import pytest

from src.common.coords import NormPoint
from src.common.types import ForegroundApp
from src.shell.controller import ShellController
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.tree_ops import (
    export_base_bundle,
    format_tree_summary_markdown,
    merge_base_bundle,
    summarize_base_tree,
)


def test_export_and_merge_utg_snapshot_dedup_and_accumulate() -> None:
    with tempfile.TemporaryDirectory() as td:
        db1 = SQLiteUTG(os.path.join(td, "db1.db"))
        db2 = SQLiteUTG(os.path.join(td, "db2.db"))
        try:
            s1 = db1.upsert_state("com.app.a", ".Main", 0x1111)
            d1 = db1.upsert_state("com.app.a", ".Detail", 0x2222)
            db1.upsert_edge(s1, "open_detail", "tap", NormPoint(0.5, 0.5), dst_state_id=d1, confidence=0.8)
            db1.upsert_edge(s1, "open_detail", "tap", NormPoint(0.5, 0.5), dst_state_id=d1, confidence=0.8)

            s2 = db2.upsert_state("com.app.a", ".Main", 0x1111)
            d2 = db2.upsert_state("com.app.a", ".Detail", 0x2222)
            db2.upsert_edge(s2, "open_detail", "tap", NormPoint(0.51, 0.52), dst_state_id=d2, confidence=0.9)
            db2.upsert_edge(s2, "extra_btn", "tap", NormPoint(0.2, 0.3), confidence=0.95)

            snap = db1.export_utg_snapshot()
            assert snap["schema_version"] == 1
            assert len(snap["states"]) == 2
            assert len(snap["edges"]) == 1

            res = db2.merge_utg_snapshot(snap)
            assert res["states_added"] == 0  # deduplicated
            assert res["edges_merged"] == 1
            assert res["edges_added"] == 0

            merged = db2.lookup_edge(s2, "open_detail")
            assert merged is not None
            assert merged.hit_count == 3  # 1 from db2 + 2 from db1
        finally:
            db1.close()
            db2.close()


def test_export_and_merge_base_bundle_with_shell() -> None:
    with tempfile.TemporaryDirectory() as td:
        utg1 = SQLiteUTG(os.path.join(td, "u1.db"))
        utg2 = SQLiteUTG(os.path.join(td, "u2.db"))
        sh1 = ShellController(conn=utg1.conn)
        sh2 = ShellController(conn=utg2.conn)
        try:
            s1 = utg1.upsert_state("com.app.b", ".Home", 0xAAAA)
            utg1.upsert_edge(s1, "go", "tap", NormPoint(0.3, 0.4), confidence=0.9)
            fg = ForegroundApp("com.app.b", ".Home")
            ctx = sh1.prepare_step(
                __import__("numpy").zeros((200, 100, 3), dtype=__import__("numpy").uint8),
                fg,
                device_id="dev1",
                app_version="1.0",
            )
            sh1.record_tier_outcome("l15", False, ctx)

            bundle = export_base_bundle(utg1, sh1)
            assert bundle["schema_version"] == 1
            assert bundle["shell"] is not None

            out = merge_base_bundle(utg2, sh2, bundle)
            assert out["utg"]["states_added"] == 1
            assert out["utg"]["edges_added"] == 1
            assert out["shell"] is not None
            assert sh2.inspect_status()["route_count"] >= 1
        finally:
            utg1.close()
            utg2.close()


def test_summarize_base_tree_and_markdown_with_trace() -> None:
    with tempfile.TemporaryDirectory() as td:
        utg = SQLiteUTG(os.path.join(td, "u.db"))
        try:
            s1 = utg.upsert_state("com.app.c", ".Main", 0x3333)
            utg.upsert_edge(s1, "good_skill", "tap", NormPoint(0.5, 0.5), confidence=0.95)
            utg.upsert_edge(s1, "good_skill", "tap", NormPoint(0.5, 0.5), confidence=0.95)
            utg.upsert_edge(s1, "flaky_skill", "tap", NormPoint(0.1, 0.1), confidence=0.9)
            for _ in range(3):
                utg.record_edge_failure(s1, "flaky_skill")

            trace_path = os.path.join(td, "trace.jsonl")
            with open(trace_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"package": "com.app.c", "intent_key": "good_skill", "success": True}) + "\n")
                f.write(json.dumps({"package": "com.app.c", "intent_key": "flaky_skill", "success": False}) + "\n")

            summary = summarize_base_tree(utg, trace_jsonl_path=trace_path)
            assert summary["overview"]["state_count"] == 1
            assert summary["overview"]["demoted_edges"] == 1
            assert summary["overview"]["trace_steps"] == 2
            assert summary["overview"]["trace_success_rate"] == 0.5
            assert any(s["intent_key"] == "good_skill" for s in summary["reusable_skills"])
            assert any(h["intent_key"] == "flaky_skill" for h in summary["failure_hotspots"])

            md = format_tree_summary_markdown(summary)
            assert "# DT-4V Base Tree Summary" in md
            assert "good_skill" in md
            assert "flaky_skill" in md
        finally:
            utg.close()


def test_invalid_snapshot_and_bundle_rejected() -> None:
    with tempfile.TemporaryDirectory() as td:
        utg = SQLiteUTG(os.path.join(td, "u.db"))
        try:
            with pytest.raises(ValueError):
                utg.merge_utg_snapshot({"schema_version": 99, "states": [], "edges": []})
            with pytest.raises(ValueError):
                utg.merge_utg_snapshot(
                    {
                        "schema_version": 1,
                        "states": [],
                        "edges": [
                            {
                                "src_package": "a.b",
                                "src_activity": ".A",
                                "src_phash": "0001",
                                "intent_key": "k",
                                "norm_x": float("nan"),
                            }
                        ],
                    }
                )
            with pytest.raises(ValueError):
                merge_base_bundle(utg, None, {"schema_version": 2, "utg": {}})
            for bad_phash in ("", "not_hex"):
                with pytest.raises(ValueError):
                    utg.merge_utg_snapshot(
                        {
                            "schema_version": 1,
                            "states": [{"package": "a.b", "activity": ".A", "phash": bad_phash}],
                            "edges": [],
                        }
                    )
            for bad_roi in ("not-json", "[0.1, 0.2, 0.3]", "[0.8, 0.2, 0.4, 0.9]", "[0.1, 0.2, 1.5, 0.9]"):
                with pytest.raises(ValueError):
                    utg.merge_utg_snapshot(
                        {
                            "schema_version": 1,
                            "states": [],
                            "edges": [
                                {
                                    "src_package": "a.b",
                                    "src_activity": ".A",
                                    "src_phash": "0001",
                                    "intent_key": "k",
                                    "roi_json": bad_roi,
                                }
                            ],
                        }
                    )
        finally:
            utg.close()
