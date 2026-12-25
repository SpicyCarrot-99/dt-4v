"""Synthetic tests for the live run-flow route. No devices, credentials or model calls."""
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from src import cli
from src.common.types import ActionSpec, ActionType, ForegroundApp
from src.l0_bus import factory
from src.l0_bus.protocol_bridge import AdbProtocolBridge, parse_unique_focused_window
from src.l0_bus.shizuku_bus import ShizukuProtocolBridge
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.runner import TrackBRunner

HOME = ForegroundApp("com.example.demo", ".Home")
TARGET = {"package": "com.example.demo", "activity": "com.example.demo.Home"}
WIN = "mCurrentFocus=Window{a1 u0 com.example.demo/.Home}"
DIALOG = "mCurrentFocus=Window{a2 u0 NotificationShade}"


@pytest.mark.parametrize("narrow", [WIN, DIALOG + "\nmFocusedApp=ActivityRecord{b u0 com.example.demo/.Home}", WIN + "\n" + DIALOG, "mCurrentFocus=null", ""])
def test_probe_requires_unique_focused_window(narrow):
    assert parse_unique_focused_window(narrow) == (HOME if narrow == WIN else ForegroundApp("unknown"))


@pytest.mark.parametrize("kind", ["adb", "shizuku"])
def test_fresh_bypasses_existing_foreground_cache(monkeypatch, kind):
    method = "_adb_shell" if kind == "adb" else "_rish_shell"
    bridge = AdbProtocolBridge(adb_path="unused", cache_ttl_s=300) if kind == "adb" else ShizukuProtocolBridge(rish_path="unused", cache_ttl_s=300)
    shell = Mock(side_effect=[WIN, DIALOG])
    monkeypatch.setattr(bridge, method, shell)
    assert bridge.get_foreground_app() == HOME
    assert bridge.get_foreground_app() == HOME
    assert bridge.get_foreground_app_fresh() == ForegroundApp("unknown")
    assert shell.call_count == 2


@pytest.fixture
def run(monkeypatch, tmp_path, capsys):
    # No --mock: exercise the real CLI branch with only the L0 transport replaced.
    # Synthetic frames and exact focus facts are independently controlled.
    def case(steps, *, focus=HOME, changed=True, seq=2, black=False, protected=False,
             done=False, probe=True, observed_before=ForegroundApp("com.example.demo", ".First")):
        video, touch, proto = cli._make_mock_bus()
        first = np.full((64, 64, 3), 110, np.uint8)
        last = np.random.default_rng(33).integers(20, 241, size=first.shape, dtype=np.uint8) if changed else first
        if black:
            last = np.zeros_like(first)
        observed = Mock(return_value=focus, side_effect=focus if isinstance(focus, Exception) else None)
        monkeypatch.setattr(proto, "get_foreground_app", lambda: observed_before)
        monkeypatch.setattr(proto, "get_foreground_app_fresh", observed if probe else None)
        launched = Mock(return_value=True)
        monkeypatch.setattr(proto, "launch_intent", launched)
        monkeypatch.setattr(factory, "create_l0_bus", lambda **kw: (video, touch, proto, "adb"))
        monkeypatch.setattr(TrackBRunner, "_wait_settled_frame", lambda self, min_seq=0, **kw:
                            (last, seq) if min_seq else (np.zeros_like(first) if protected else first, 1))
        if done:
            monkeypatch.setattr(TrackBRunner, "_select_action", lambda self, **kw: (ActionSpec(ActionType.DONE), "l2"))
        monkeypatch.setattr(SQLiteUTG, "upsert_edge", Mock(side_effect=AssertionError("must not learn unproven action causality")))
        path = tmp_path / "flow.yaml"
        path.write_text(yaml.safe_dump({"intent": "android.settings.SETTINGS", "steps": steps}), encoding="utf-8")
        out = cli.main(["run-flow", str(path), "--db", str(tmp_path / "test.db"), "--no-shell"])
        return out, capsys.readouterr().out, touch.actions, launched.call_count, observed.call_count
    return case


@pytest.mark.parametrize("action", ["back", "wait", "done"])
def test_animated_wrong_target_never_advances(run, action):
    steps = [{"id": "nav", "action": action, "duration_ms": 1, "expected_foreground": TARGET}, {"action": "home"}]
    rc, log, acts, _, probes = run(steps, focus=ForegroundApp("com.example.demo", ".Other"), done=action == "done")
    assert rc == 1 and "FOREGROUND_TARGET_NOT_OBSERVED" in log and "foreground_goal=not_verified" in log
    assert acts == (["back"] if action == "back" else []) and probes == 1 and "[Step 2]" not in log


def test_identical_pixels_can_verify_exact_window(run):
    rc, log, acts, _, _ = run([{"action": "back", "expected_foreground": TARGET}], changed=False)
    assert rc == 0 and "foreground_goal=verified" in log and acts == ["back"]


@pytest.mark.parametrize("kwargs,why,n", [
    ({"focus": ForegroundApp("com.other.app", ".Home")}, "TARGET_NOT_OBSERVED", 1),
    ({"focus": ForegroundApp("unknown")}, "PROBE_UNAVAILABLE", 1),
    ({"focus": RuntimeError("probe failed")}, "PROBE_UNAVAILABLE", 1),
    ({"black": True}, "Near-black", 0),
    ({"protected": True}, "Near-black", 0),
    ({"seq": 1}, "FRAME_UNAVAILABLE", 0),
    ({"focus": ForegroundApp("com.bank.app", ".Home")}, "SENSITIVE_FOREGROUND", 1),
    ({"observed_before": ForegroundApp("com.bank.app", ".Home")}, "Safety pause", 0),
])
def test_unavailable_or_unsafe_never_reports_verified(run, kwargs, why, n):
    rc, log, _, _, probes = run([{"action": "back", "expected_foreground": TARGET}], **kwargs)
    assert rc == 1 and why in log and "foreground_goal=not_verified" in log and probes == n


@pytest.mark.parametrize("bad", [None, {}, {"package": "*", "activity": ".Home"}, {"package":"com.example.demo"}, {**TARGET,"text":"ok"}])
def test_bad_late_schema_precedes_all_side_effects(run, bad):
    rc, _, acts, launches, _ = run([{"action": "back"}, {"action": "back", "expected_foreground": bad}])
    assert rc != 0 and acts == [] and launches == 0


def test_unsupported_bridge_stops_before_intent(run):
    rc, log, acts, launches, _ = run([{"action": "back", "expected_foreground": TARGET}], probe=False)
    assert rc != 0 and "PROBE_UNAVAILABLE" in log and acts == [] and launches == 0


def test_legacy_flow_keeps_progress_behavior_not_goal_claim(run):
    rc, log, acts, _, probes = run([{"action": "back"}], probe=False)
    assert rc == 0 and "success=True" in log and "foreground_goal=unspecified" in log
    assert probes == 0 and acts == ["back"]
