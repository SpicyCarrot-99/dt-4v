"""Tests for ProtocolBus app_version/device_id helpers, bridge caching, and bench_latency smoke."""
from __future__ import annotations

import os
import subprocess
import sys

from src.l0_bus import protocol_bridge, shizuku_bus
from src.l0_bus.interfaces import ProtocolBus
from src.l0_bus.protocol_bridge import (
    AdbProtocolBridge,
    is_valid_android_package,
    normalize_device_serial,
    parse_app_version_from_dumpsys,
)
from src.l0_bus.shizuku_bus import ShizukuProtocolBridge


def test_protocol_bus_default_methods() -> None:
    class _DummyBus(ProtocolBus):
        def launch_intent(self, uri_or_component: str) -> bool:
            return True

        def get_foreground_app(self):  # type: ignore[override]
            return None

    bus = _DummyBus()
    assert bus.get_app_version("com.example.app") == ""
    assert bus.get_device_id() == ""


def test_is_valid_android_package() -> None:
    assert is_valid_android_package("com.android.settings")
    assert is_valid_android_package("com.tencent.mm")
    assert is_valid_android_package("a.b_1.c2")
    assert not is_valid_android_package("")
    assert not is_valid_android_package("settings")
    assert not is_valid_android_package("1com.example.app")
    assert not is_valid_android_package("com.example.app;rm -rf /")
    assert not is_valid_android_package("com.example..app")


def test_parse_app_version_from_dumpsys_and_hidden_truncation() -> None:
    out = (
        "  versionCode=12345 minSdk=26 targetSdk=34\n"
        "  versionName=2.4.1\n"
        "Hidden system packages:\n"
        "  versionCode=99999\n"
        "  versionName=9.9.9\n"
    )
    assert parse_app_version_from_dumpsys(out) == "2.4.1(12345)"

    hidden_only = "Hidden system packages:\n  versionCode=99999\n  versionName=9.9.9\n"
    assert parse_app_version_from_dumpsys(hidden_only) == ""

    null_name = "  versionName=null\n  versionCode=42\n"
    assert parse_app_version_from_dumpsys(null_name) == "42"

    name_only = "  versionName=1.0.0\n"
    assert parse_app_version_from_dumpsys(name_only) == "1.0.0"
    assert parse_app_version_from_dumpsys("") == ""


def test_normalize_device_serial() -> None:
    assert normalize_device_serial("  ABC12345\r\n") == "ABC12345"
    assert normalize_device_serial("") == ""
    assert normalize_device_serial("   \r\n") == ""
    assert normalize_device_serial("unknown") == ""
    assert normalize_device_serial("UNKNOWN\n") == ""


def test_adb_bridge_caching_positive_and_negative_ttl(monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr(protocol_bridge.time, "perf_counter", lambda: now[0])

    calls = []
    bridge = AdbProtocolBridge(adb_path="adb", failure_cache_ttl_s=30.0)

    def fake_shell(*args: str, timeout: float = 3.0) -> str:
        calls.append(args)
        if args[:2] == ("dumpsys", "package"):
            if len(calls) == 1:
                return ""
            return "versionName=3.1.0\nversionCode=310\n"
        if args[:2] == ("getprop", "ro.serialno"):
            if sum(1 for c in calls if c[:2] == ("getprop", "ro.serialno")) == 1:
                return "unknown\n"
            return "DEV-9988\r\n"
        return ""

    monkeypatch.setattr(bridge, "_adb_shell", fake_shell)

    # Invalid package never hits shell
    assert bridge.get_app_version("bad_pkg") == ""
    assert len(calls) == 0

    # Negative cache for 30s
    assert bridge.get_app_version("com.demo.app") == ""
    assert len(calls) == 1
    now[0] += 10.0
    assert bridge.get_app_version("com.demo.app") == ""
    assert len(calls) == 1

    # After 30s TTL expires, re-queries and caches positive permanently
    now[0] += 25.0
    assert bridge.get_app_version("com.demo.app") == "3.1.0(310)"
    assert len(calls) == 2
    now[0] += 1000.0
    assert bridge.get_app_version("com.demo.app") == "3.1.0(310)"
    assert len(calls) == 2

    # Device ID: "unknown" rejected & negative-cached for 30s
    assert bridge.get_device_id() == ""
    assert len(calls) == 3
    now[0] += 10.0
    assert bridge.get_device_id() == ""
    assert len(calls) == 3
    now[0] += 25.0
    assert bridge.get_device_id() == "DEV-9988"
    assert len(calls) == 4
    now[0] += 1000.0
    assert bridge.get_device_id() == "DEV-9988"
    assert len(calls) == 4


def test_shizuku_bridge_caching_positive_and_negative_ttl(monkeypatch) -> None:
    now = [200.0]
    monkeypatch.setattr(shizuku_bus.time, "perf_counter", lambda: now[0])

    calls = []

    def fake_runner(args: list[str], timeout: float) -> str:
        calls.append(tuple(args))
        if args[:2] == ["dumpsys", "package"]:
            if len(calls) == 1:
                return ""
            return "versionName=5.0\nversionCode=50\n"
        if args[:2] == ["getprop", "ro.serialno"]:
            if sum(1 for c in calls if c[:2] == ("getprop", "ro.serialno")) == 1:
                return "unknown\r\n"
            return "SHIZUKU-01\n"
        return ""

    bridge = ShizukuProtocolBridge(rish_path="rish", failure_cache_ttl_s=30.0, runner=fake_runner)

    assert bridge.get_app_version("invalid") == ""
    assert len(calls) == 0

    assert bridge.get_app_version("com.shizuku.app") == ""
    assert len(calls) == 1
    now[0] += 15.0
    assert bridge.get_app_version("com.shizuku.app") == ""
    assert len(calls) == 1
    now[0] += 20.0
    assert bridge.get_app_version("com.shizuku.app") == "5.0(50)"
    assert len(calls) == 2
    now[0] += 500.0
    assert bridge.get_app_version("com.shizuku.app") == "5.0(50)"
    assert len(calls) == 2

    assert bridge.get_device_id() == ""
    assert len(calls) == 3
    now[0] += 15.0
    assert bridge.get_device_id() == ""
    assert len(calls) == 3
    now[0] += 20.0
    assert bridge.get_device_id() == "SHIZUKU-01"
    assert len(calls) == 4
    now[0] += 500.0
    assert bridge.get_device_id() == "SHIZUKU-01"
    assert len(calls) == 4


def test_bench_latency_smoke() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run(
        [sys.executable, os.path.join(repo_root, "bench", "bench_latency.py")],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode == 0, f"bench_latency.py failed:\n{proc.stdout}\n{proc.stderr}"
    assert "Track A Policy Engine evaluate" in proc.stdout
    assert "Shell-Main full cycle (WAL)" in proc.stdout
