"""Tests for Shell-Main CLI ops, store reset/listing, controller double-tier strip, and engine forwarding."""
from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.cli import _resolve_stable_device_id, main
from src.common.coords import NormPoint
from src.engine import DT4VEngine
from src.shell.controller import ShellController
from src.shell.store import ShellMemoryStore


def test_reset_memory_purges_three_tables_and_caches_without_resurrection(tmp_path) -> None:
    db_path = str(tmp_path / "shell_reset.db")
    ctrl = ShellController(db_path=db_path)
    try:
        pkg = "com.example.app"
        other_pkg = "com.example.other"
        orient = "portrait_0.45"

        # Seed geo calibration + samples for both packages
        for _ in range(3):
            ctrl.record_manual_correction(
                pred_pt=NormPoint(0.50, 0.50),
                true_pt=NormPoint(0.56, 0.54),
                package=pkg,
                orientation_bucket=orient,
                device_id="dev1",
                tier="l15",
            )
            ctrl.record_manual_correction(
                pred_pt=NormPoint(0.20, 0.20),
                true_pt=NormPoint(0.25, 0.25),
                package=other_pkg,
                orientation_bucket=orient,
                device_id="dev1",
                tier="l15",
            )

        # Seed grid weights
        ctrl.grid.record_outcome(NormPoint(0.5, 0.5), success=True, package=pkg, activity="Main", skeleton_hash="sk1")
        ctrl.grid.record_outcome(NormPoint(0.5, 0.5), success=True, package=other_pkg, activity="Main", skeleton_hash="sk2")

        assert len(ctrl.store.list_geo_records(package=pkg)) == 1
        assert len(ctrl.store.list_grid_summary(package=pkg)) == 1

        # Reset only pkg
        deleted = ctrl.reset_memory(package=pkg)
        assert deleted["geo_calibrations"] == 1
        assert deleted["geo_samples"] == 3
        assert deleted["grid_weights"] == 1

        # Verify caches evicted for pkg, other_pkg untouched
        assert all(k[1] != pkg for k in ctrl.store._geo_cache)
        assert all(k[0] != pkg for k in ctrl.store._grid_cache)
        assert all(k[0] != pkg for k in ctrl.store._page_skeletons)
        assert len(ctrl.store.list_geo_records(package=other_pkg)) == 1
        assert len(ctrl.store.list_grid_summary(package=other_pkg)) == 1

        # Subsequent update on pkg must NOT resurrect old bias (+0.06, +0.04)
        ctrl.record_manual_correction(
            pred_pt=NormPoint(0.50, 0.50),
            true_pt=NormPoint(0.50, 0.50),
            package=pkg,
            orientation_bucket=orient,
            device_id="dev1",
            tier="l15",
        )
        cal = ctrl.geo.calibrate(NormPoint(0.50, 0.50), device_id="dev1", package=pkg, orientation_bucket=f"{orient}|l15")
        assert abs(cal.x - 0.50) < 1e-4
        assert abs(cal.y - 0.50) < 1e-4
    finally:
        ctrl.close()


def test_cli_shell_status_missing_db_does_not_create_file(tmp_path, capsys) -> None:
    missing_db = tmp_path / "nonexistent.db"
    rc = main(["shell", "status", "--db", str(missing_db)])
    assert rc == 0
    assert not missing_db.exists()
    out = json.loads(capsys.readouterr().out)
    assert out == {
        "db_exists": False,
        "geo_count": 0,
        "grid_count": 0,
        "route_count": 0,
        "geo_records": [],
        "grid_records": [],
        "route_records": [],
    }


def test_cli_shell_reset_requires_package_or_all_and_missing_db(tmp_path, capsys) -> None:
    db_path = tmp_path / "missing.db"
    rc = main(["shell", "reset", "--db", str(db_path)])
    assert rc == 2
    assert not db_path.exists()

    rc_missing = main(["shell", "reset", "--all", "--db", str(db_path)])
    assert rc_missing == 0
    assert not db_path.exists()
    out = json.loads(capsys.readouterr().out)
    assert out["db_exists"] is False
    assert out["geo_calibrations"] == 0


def test_cli_shell_calibrate_range_grid1000_and_double_tier_strip(tmp_path, capsys) -> None:
    db_path = tmp_path / "cal.db"

    # Out of range [0, 1]
    rc_bad = main(
        [
            "shell",
            "calibrate",
            "--package",
            "com.test.app",
            "--pred",
            "1.5",
            "0.5",
            "--true",
            "0.5",
            "0.5",
            "--db",
            str(db_path),
        ]
    )
    assert rc_bad != 0

    # Out of range [0, 1000] with --grid1000
    rc_bad_grid = main(
        [
            "shell",
            "calibrate",
            "--package",
            "com.test.app",
            "--pred",
            "500",
            "500",
            "--true",
            "1005",
            "500",
            "--grid1000",
            "--db",
            str(db_path),
        ]
    )
    assert rc_bad_grid != 0

    # Valid --grid1000 + double-tier orient string
    rc_ok = main(
        [
            "shell",
            "calibrate",
            "--pkg",
            "com.test.app",
            "--pred",
            "500",
            "400",
            "--true",
            "520",
            "410",
            "--grid1000",
            "--tier",
            "l15",
            "--orient",
            "portrait_0.45|l15",
            "--db",
            str(db_path),
        ]
    )
    assert rc_ok == 0
    out = json.loads(capsys.readouterr().out)
    assert out["pred"] == [0.5, 0.4]
    assert out["true"] == [0.52, 0.41]

    store = ShellMemoryStore(db_path=str(db_path))
    try:
        recs = store.list_geo_records(package="com.test.app")
        assert len(recs) == 1
        assert recs[0]["orientation_bucket"] == "portrait_0.45|l15"
    finally:
        store.close()


def test_resolve_stable_device_id() -> None:
    proto_with_id = MagicMock()
    proto_with_id.get_device_id.return_value = "pixel-8-pro"
    assert _resolve_stable_device_id(proto_with_id, MagicMock(), "127.0.0.1:5555", "adb") == "pixel-8-pro"

    proto_no_id = object()
    assert _resolve_stable_device_id(proto_no_id, object(), "127.0.0.1:5555", "adb") == "local-adb"
    assert _resolve_stable_device_id(proto_no_id, object(), "emulator-5554", "adb") == "emulator-5554"

    vid = MagicMock()
    vid._device_name = "scrcpy-dev"
    assert _resolve_stable_device_id(proto_no_id, vid, None, "adb") == "scrcpy-dev"
    assert _resolve_stable_device_id(proto_no_id, object(), None, "shizuku") == "shizuku"


def test_dt4v_engine_forwards_shell_kwargs(tmp_path) -> None:
    from src.track_b.l1_utg import SQLiteUTG

    video = MagicMock()
    touch = MagicMock()
    proto = MagicMock()
    proto.get_app_version.return_value = "1.2.3"
    utg = SQLiteUTG(str(tmp_path / "utg.db"))
    try:
        eng = DT4VEngine(
            video,
            touch,
            proto,
            utg=utg,
            device_id="dev-xyz",
            enable_shell=False,
        )
        assert eng.track_b.device_id == "dev-xyz"
        assert eng.track_b.shell is None
        assert eng.track_b.app_version_provider is proto.get_app_version
    finally:
        utg.close()
