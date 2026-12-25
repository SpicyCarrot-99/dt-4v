"""Offline launch acknowledgement tests; no Android device, model or real profile."""
import subprocess
from unittest.mock import Mock

import pytest
import yaml

from src import cli
from src.l0_bus.protocol_bridge import AdbProtocolBridge
from src.l0_bus.shizuku_bus import ShizukuProtocolBridge


@pytest.mark.parametrize("bridge_cls,kw", [
    (AdbProtocolBridge, {"adb_path": "unused"}),
    (ShizukuProtocolBridge, {"rish_path": "unused"}),
])
@pytest.mark.parametrize("target,rc,out,err,expected", [
    ("android.settings.SETTINGS", 0, "Starting: Intent { act=android.settings.SETTINGS }", "", True),
    ("com.demo.app", 0, "Events injected: 1", "", True),
    ("android.settings.SETTINGS", 1, "Starting: Intent { act=android.settings.SETTINGS }", "", False),
    ("android.settings.SETTINGS", 0, "Starting: Intent { act=android.settings.SETTINGS }", "Error type 3", False),
    ("android.settings.SETTINGS", 0, "Starting: Intent { act=demo }", "java.lang.SecurityException: denied", False),
    ("com.demo.app", 0, "No activities found to run, monkey aborted.", "", False),
    ("com.demo.app", 0, "Events injected: 0", "", False),
    ("android.settings.SETTINGS", 0, "", "", False),
    ("android.settings.SETTINGS", 0, "unrecognized output", "", False),
])
def test_transport_receipt(monkeypatch, bridge_cls, kw, target, rc, out, err, expected):
    run = Mock(return_value=subprocess.CompletedProcess([], rc, out, err))
    monkeypatch.setattr(subprocess, "run", run)
    assert bridge_cls(**kw).launch_intent(target) is expected
    assert run.call_count == 1


@pytest.mark.parametrize("route", ["run-flow", "auto", "explore"])
@pytest.mark.parametrize("ack", [False, True])
def test_flow_launch_precedes_all_steps(monkeypatch, tmp_path, capsys, route, ack):
    # Keep all normal CLI/runner code; only replace the pre-existing mock bus's launch receipt.
    bus = cli._make_mock_bus()
    launch = Mock(return_value=ack)
    monkeypatch.setattr(bus[2], "launch_intent", launch)
    monkeypatch.setattr(cli, "_make_mock_bus", lambda: bus)
    flow = tmp_path / "fixture.yaml"
    flow.write_text(yaml.safe_dump({"intent": "android.settings.SETTINGS", "steps": [{"action": "back"}]}))
    report = tmp_path / "report.md"
    if route == "auto":
        args = ["auto", "--flow", str(flow)]
    elif route == "explore":
        manifest = tmp_path / "seeds.yaml"
        manifest.write_text(yaml.safe_dump({"flows": [str(flow)]}))
        args = ["explore", "--rounds", "1", "--seeds", str(manifest), "--out-md", str(report)]
    else:
        args = ["run-flow", str(flow)]
    rc = cli.main([*args, "--mock", "--db", str(tmp_path / "scratch.sqlite"), "--no-shell"])
    launch.assert_called_once_with("android.settings.SETTINGS")
    assert bus[1].actions == (["back"] if ack else [])
    assert rc == (0 if ack else 1)
    if route == "explore":
        assert report.exists() is ack
    if not ack:
        assert "FLOW_INTENT_NOT_ACKNOWLEDGED" in capsys.readouterr().err
