"""Tests for v2.1 P_route policy, 4-table reset, snapshot export/import and sanitization."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest

from src.cli import main
from src.common.coords import NormPoint
from src.common.types import ForegroundApp
from src.shell.controller import ShellController
from src.shell.route_policy import RoutePolicyMatrix
from src.shell.store import ShellMemoryStore

PKG = "com.example.app"
ACT = "Main"
DAY = 86400.0


def _store(tmp_path, name="s.db") -> ShellMemoryStore:
    return ShellMemoryStore(db_path=str(tmp_path / name))


def _fail_n(route: RoutePolicyMatrix, n: int, now: float, ver: str = "") -> None:
    for _ in range(n):
        route.record_tier_outcome(PKG, ACT, "l15", False, app_version=ver, now=now)


def test_route_skip_after_enough_failures(tmp_path) -> None:
    st = _store(tmp_path)
    try:
        route = RoutePolicyMatrix(st)
        now = time.time()
        assert route.should_skip_l15(PKG, ACT, now=now) is False  # no data
        _fail_n(route, 3, now)
        assert route.should_skip_l15(PKG, ACT, now=now) is False  # < min_trials
        _fail_n(route, 1, now)
        assert route.should_skip_l15(PKG, ACT, now=now) is True
        # successes restore the route
        for _ in range(8):
            route.record_tier_outcome(PKG, ACT, "l15", True, now=now)
        assert route.should_skip_l15(PKG, ACT, now=now) is False
    finally:
        st.close()


def test_probe_every_8_skips_does_not_touch_updated_at(tmp_path) -> None:
    st = _store(tmp_path)
    try:
        route = RoutePolicyMatrix(st)
        now = time.time()
        _fail_n(route, 6, now)
        ts0 = st.get_route_record(PKG, ACT, "l15")[4]
        results = [route.should_skip_l15(PKG, ACT, now=now) for _ in range(9)]
        assert results == [True] * 8 + [False]
        assert route.should_skip_l15(PKG, ACT, now=now) is True  # cycle restarts
        assert st.get_route_record(PKG, ACT, "l15")[4] == ts0
        row = st.conn.execute("SELECT updated_at FROM shell_route_stats").fetchone()
        assert row[0] == ts0
    finally:
        st.close()


def test_route_decay_and_version_reset(tmp_path) -> None:
    st = _store(tmp_path)
    try:
        route = RoutePolicyMatrix(st)
        now = 1_000_000.0
        _fail_n(route, 6, now, ver="1.0")
        assert route.should_skip_l15(PKG, ACT, app_version="1.0", now=now) is True
        # after many half-lives evidence decays to prior -> trials < min_trials -> no skip
        assert route.should_skip_l15(PKG, ACT, app_version="1.0", now=now + 120 * DAY) is False
        # app version change resets statistics
        assert route.should_skip_l15(PKG, ACT, app_version="2.0", now=now) is False
        route.record_tier_outcome(PKG, ACT, "l15", True, app_version="2.0", now=now)
        rec = st.get_route_record(PKG, ACT, "l15")
        assert rec[2] == "2.0" and rec[0] == 2.0 and rec[1] == 1.0
    finally:
        st.close()


def _seed_all(ctrl: ShellController, pkg: str = PKG) -> None:
    ctrl.record_manual_correction(NormPoint(0.5, 0.5), NormPoint(0.55, 0.52), pkg, "portrait_0.45", device_id="d1")
    ctrl.grid.record_outcome(NormPoint(0.5, 0.5), success=False, package=pkg, activity=ACT, skeleton_hash="sk")
    ctrl.route.record_tier_outcome(pkg, ACT, "l15", False)


def test_reset_memory_clears_four_tables(tmp_path) -> None:
    ctrl = ShellController(db_path=str(tmp_path / "r.db"))
    try:
        _seed_all(ctrl)
        _seed_all(ctrl, pkg="com.other")
        d = ctrl.reset_memory(package=PKG)
        assert d["route_stats"] == 1 and d["geo_calibrations"] == 1 and d["grid_weights"] == 1
        assert all(k[0] != PKG for k in ctrl.store._route_cache)
        assert len(ctrl.store.list_route_summary("com.other")) == 1
        d_all = ctrl.reset_memory()
        assert d_all["route_stats"] == 1
        assert ctrl.store._route_cache == {}
        assert ctrl.store.list_route_summary() == []
    finally:
        ctrl.close()


def test_export_import_roundtrip(tmp_path) -> None:
    a = ShellController(db_path=str(tmp_path / "a.db"))
    b = ShellController(db_path=str(tmp_path / "b.db"))
    try:
        _seed_all(a)
        snap = a.export_memory()
        assert snap["schema_version"] == 1
        snap = json.loads(json.dumps(snap))
        counts = b.import_memory(snap)
        assert counts == {"geo_calibrations": 1, "geo_samples": 1, "grid_weights": 1, "route_stats": 1}
        st = b.inspect_status()
        assert (st["geo_count"], st["grid_count"], st["route_count"]) == (1, 1, 1)
        again = b.export_memory()
        assert again["geo_calibrations"][0]["matrix"] == pytest.approx(snap["geo_calibrations"][0]["matrix"])
        assert again["grid_weights"][0]["weights"] == pytest.approx(snap["grid_weights"][0]["weights"])
        assert again["route_stats"] == snap["route_stats"]
        # re-import replaces samples of the same geo key (no duplicates)
        b.import_memory(snap)
        n = b.store.conn.execute("SELECT COUNT(*) FROM shell_geo_samples").fetchone()[0]
        assert n == 1
        # package filter
        assert a.export_memory(package="nope")["geo_calibrations"] == []
    finally:
        a.close()
        b.close()


def test_import_rejects_bad_schema_and_nan_inf(tmp_path) -> None:
    a = ShellController(db_path=str(tmp_path / "a.db"))
    b = ShellController(db_path=str(tmp_path / "b.db"))
    try:
        _seed_all(a)
        good = json.loads(json.dumps(a.export_memory()))

        bad = json.loads(json.dumps(good))
        bad["schema_version"] = 2
        with pytest.raises(ValueError):
            b.import_memory(bad)

        for mutate in (
            lambda s: s["geo_calibrations"][0]["matrix"].__setitem__(0, float("nan")),
            lambda s: s["grid_weights"][0]["weights"].__setitem__(3, float("inf")),
            lambda s: s["route_stats"][0].__setitem__("alpha_succ", float("inf")),
            lambda s: s["geo_samples"][0].__setitem__("pred_x", float("nan")),
        ):
            snap = json.loads(json.dumps(good))
            mutate(snap)
            with pytest.raises(ValueError):
                b.import_memory(snap)
        assert b.inspect_status()["geo_count"] == 0
    finally:
        a.close()
        b.close()


def test_import_clamps_out_of_bounds_and_purges_old_samples(tmp_path) -> None:
    a = ShellController(db_path=str(tmp_path / "a.db"))
    b = ShellController(db_path=str(tmp_path / "b.db"))
    try:
        _seed_all(a)
        snap = json.loads(json.dumps(a.export_memory()))
        snap["geo_calibrations"][0]["matrix"] = [9.0, 5.0, 3.0, 5.0, -9.0, 4.0]
        snap["grid_weights"][0]["weights"] = [50.0] * 192 + [-3.0] * 192
        snap["route_stats"][0].update({"alpha_succ": -5.0, "beta_fail": 0.2, "probe_counter": -4})

        # pre-existing stale sample on same geo key must be purged
        b.record_manual_correction(NormPoint(0.1, 0.1), NormPoint(0.15, 0.15), PKG, "portrait_0.45", device_id="d1")
        b.record_manual_correction(NormPoint(0.2, 0.2), NormPoint(0.25, 0.25), PKG, "portrait_0.45", device_id="d1")
        assert b.store.conn.execute("SELECT COUNT(*) FROM shell_geo_samples").fetchone()[0] == 2

        b.import_memory(snap)
        assert b.store.conn.execute("SELECT COUNT(*) FROM shell_geo_samples").fetchone()[0] == 1

        out = b.export_memory()
        m = np.asarray(out["geo_calibrations"][0]["matrix"]).reshape(2, 3)
        assert 0.92 <= m[0, 0] <= 1.08 and 0.92 <= m[1, 1] <= 1.08
        assert abs(m[0, 1]) <= 0.04 + 1e-9 and abs(m[1, 0]) <= 0.04 + 1e-9
        w = np.asarray(out["grid_weights"][0]["weights"])
        assert w.min() >= 0.10 - 1e-6 and w.max() <= 2.00 + 1e-6
        r = out["route_stats"][0]
        assert r["alpha_succ"] >= 1.0 and r["beta_fail"] >= 1.0 and r["probe_counter"] == 0

        # out-of-range samples / non-positive weight rejected
        for key, val in (("pred_x", 1.5), ("true_y", -0.1), ("weight", 0.0)):
            bad = json.loads(json.dumps(a.export_memory()))
            bad["geo_samples"][0][key] = val
            with pytest.raises(ValueError):
                b.import_memory(bad)
    finally:
        a.close()
        b.close()


def test_cli_export_import_roundtrip(tmp_path, capsys) -> None:
    db_a, db_b, f = tmp_path / "a.db", tmp_path / "b.db", tmp_path / "snap.json"
    ctrl = ShellController(db_path=str(db_a))
    _seed_all(ctrl)
    ctrl.close()
    assert main(["shell", "export", "--out", str(f), "--db", str(db_a)]) == 0
    assert main(["shell", "import", "--in", str(f), "--db", str(db_b)]) == 0
    capsys.readouterr()
    assert main(["shell", "status", "--db", str(db_b)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["route_count"] == 1 and out["geo_count"] == 1

    # invalid snapshot -> exit 2 (Python json accepts NaN literal)
    snap = json.loads(f.read_text(encoding="utf-8"))
    snap["geo_calibrations"][0]["matrix"][0] = float("nan")
    f.write_text(json.dumps(snap), encoding="utf-8")
    assert main(["shell", "import", "--in", str(f), "--db", str(db_b)]) == 2
    assert main(["shell", "import", "--in", str(tmp_path / "missing.json"), "--db", str(db_b)]) == 2
    assert main(["shell", "export", "--out", str(f), "--db", str(tmp_path / "none.db")]) == 2
    assert not (tmp_path / "none.db").exists()


def test_three_pillar_wal_cycle_p95_under_5ms(tmp_path) -> None:
    ctrl = ShellController(db_path=str(tmp_path / "bench.db"))
    try:
        frame = np.random.default_rng(0).integers(0, 255, (2400, 1080, 3), dtype=np.uint8)
        fg = ForegroundApp(package=PKG, activity=ACT)
        for _ in range(5):
            ctrl.route.record_tier_outcome(PKG, ACT, "l15", False)
        lat = []
        for _ in range(100):
            t0 = time.perf_counter()
            ctx = ctrl.prepare_step(frame, fg, device_id="dev", app_version="1.0")
            res = ctrl.transform_tap(NormPoint(0.5, 0.5), "l15", ctx)
            ctrl.should_skip_l15(ctx)
            ctrl.record_tier_outcome("l15", False, ctx)
            ctrl.record_step_outcome(res.exec_point, False, ctx)
            lat.append((time.perf_counter() - t0) * 1000.0)
        assert float(np.percentile(lat, 95)) < 5.0
    finally:
        ctrl.close()
