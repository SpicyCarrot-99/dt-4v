"""Offline agent-step contract tests: all L0 objects are fakes, never devices."""
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from src.common.types import ForegroundApp, FramePacket
from src.guardrails.safety import SafetyGuard
from tools import agent_step as step


FG = ForegroundApp("org.example.reader", ".Reader")


class FakeVideo:
    def __init__(self, owner):
        self.owner = owner
        self.stopped = False
        self.waits = []
        self.post_count = 0

    def start(self):
        if self.owner.start_error:
            raise RuntimeError("private device error")

    def stop(self):
        self.stopped = True
        if self.owner.stop_error:
            raise RuntimeError("private cleanup error")

    def get_resolution(self):
        h, w = self.owner.frame.shape[:2]
        return self.owner.resolution or (w, h)

    def wait_for_frame(self, after_seq=0, timeout=1):
        self.waits.append((after_seq, timeout))
        if self.owner.no_initial:
            return None
        if after_seq == 0:
            return FramePacket(self.owner.frame.copy(), time.perf_counter(), 1)
        self.post_count += 1
        mode = self.owner.post_mode
        if mode == "none":
            return None
        if mode == "cached":
            return FramePacket(self.owner.frame.copy(), time.perf_counter(), 1)
        if mode == "during" or (mode == "during_then_fresh" and self.post_count == 1):
            return FramePacket(self.owner.frame.copy(), self.owner.during, 2)
        frame = self.owner.post_frame if self.owner.post_frame is not None else self.owner.frame
        return FramePacket(frame.copy(), time.perf_counter(), 2 + self.post_count)


class FakeTouch:
    def __init__(self, owner):
        self.owner = owner
        self.calls = []

    def inject(self, action, point=None):
        self.calls.append((action, point))
        self.owner.during = time.perf_counter()
        if self.owner.before_inject:
            self.owner.before_inject()
        if self.owner.inject_error:
            raise RuntimeError("private transport error after possible injection")

    def tap(self, point, humanize=False):
        assert humanize is False
        self.inject("tap", point)

    def press_back(self):
        self.inject("back")

    def press_home(self):
        self.inject("home")


class FakeProtocol:
    cache_ttl_s = 123

    def __init__(self, owner):
        self.owner = owner
        self.queries = 0

    def get_foreground_app(self):
        assert self.cache_ttl_s == 0
        i = min(self.queries, len(self.owner.foregrounds) - 1)
        self.queries += 1
        return self.owner.foregrounds[i]


class FakeL0:
    def __init__(self):
        self.frame = np.random.default_rng(42).integers(20, 240, (120, 80, 3), dtype=np.uint8)
        self.foregrounds = [FG]
        self.post_frame = None
        self.post_mode = "fresh"
        self.during = 0
        self.start_error = False
        self.stop_error = False
        self.inject_error = False
        self.no_initial = False
        self.resolution = None
        self.before_inject = None
        self.instances = []

    def __call__(self, **kwargs):
        assert kwargs["max_size"] == 1280 and kwargs["max_fps"] == 30
        assert kwargs["transport"] in ("adb", "shizuku")
        if kwargs["transport"] == "adb":
            assert kwargs["serial"] == "fake-serial"
        video, touch, proto = FakeVideo(self), FakeTouch(self), FakeProtocol(self)
        self.instances.append((video, touch, proto))
        return video, touch, proto, kwargs["transport"]

    @property
    def calls(self):
        return [call for _, touch, _ in self.instances for call in touch.calls]


@pytest.fixture
def l0(monkeypatch):
    fake = FakeL0()
    monkeypatch.setattr(step, "create_l0_bus", fake)
    return fake


def args(tmp_path, command="observe", action="tap", **overrides):
    values = dict(command=command, action=action, transport="adb", serial="fake-serial",
                  out=str(tmp_path / ("before.png" if command == "observe" else "after.png")),
                  timeout=0.01, observation=str(tmp_path / "before.png.json"),
                  description="open article", x=40 if action == "tap" else None,
                  y=60 if action == "tap" else None)
    values.update(overrides)
    return step.argparse.Namespace(**values)


def observe(tmp_path):
    result = step.execute(args(tmp_path))
    assert "error" not in result
    return Path(result["observation"])


def rewrite_token(path, **updates):
    token = json.loads(path.read_text())
    token.update(updates)
    path.write_text(json.dumps(token))


def test_observe_saves_bound_png_and_token(tmp_path, l0):
    path = observe(tmp_path)
    token = json.loads(path.read_text())
    assert token["transport"] == "adb" and token["serial"] == "fake-serial"
    assert token["shape"] == [120, 80, 3]
    assert token["foreground"] == {"package": FG.package, "activity": FG.activity}
    assert token["image_sha256"] == hashlib.sha256(Path(token["image"]).read_bytes()).hexdigest()
    assert 0 <= time.time() - token["created_at"] < 2
    assert l0.instances[-1][0].stopped and not l0.calls


@pytest.mark.parametrize("action", ["tap", "back", "home"])
def test_single_action_and_genuinely_fresh_output(tmp_path, l0, action):
    token_path = observe(tmp_path)
    l0.before_inject = lambda: pytest_check_consumed(token_path)
    result = step.execute(args(tmp_path, "act", action))
    assert result["injected"] is True and result["verification"] == "observed"
    assert result["foreground_before"] == result["foreground_after"]
    assert result["image"] == str(tmp_path / "after.png")
    assert cv2.imread(result["image"]).shape == l0.frame.shape
    assert len(l0.calls) == 1 and l0.calls[0][0] == action
    if action == "tap":
        point = l0.calls[0][1]
        assert point.x == pytest.approx(40 / 79) and point.y == pytest.approx(60 / 119)
        assert point.to_pixel(80, 120) == (40, 60)
    assert l0.instances[-1][0].stopped


def test_home_allows_dynamic_picture_but_keeps_foreground_guard(tmp_path, l0):
    observe(tmp_path)
    l0.frame = np.random.default_rng(99).integers(20, 240, l0.frame.shape, dtype=np.uint8)
    result = step.execute(args(tmp_path, "act", "home"))
    assert result["injected"] is True and l0.calls[0][0] == "home"


def pytest_check_consumed(path):
    assert Path(str(path) + ".consumed").exists()


@pytest.mark.parametrize("x,y", [(0, 0), (79, 119)])
def test_coordinate_edges(tmp_path, l0, x, y):
    observe(tmp_path)
    result = step.execute(args(tmp_path, "act", x=x, y=y))
    assert result["injected"] is True
    assert l0.calls[0][1].to_pixel(80, 120) == (x, y)


@pytest.mark.parametrize("x,y", [(-1, 0), (80, 0), (0, 120), (None, 0), (1.5, 0)])
def test_bad_coordinates_rejected_without_clamping(tmp_path, l0, x, y):
    observe(tmp_path)
    result = step.execute(args(tmp_path, "act", x=x, y=y))
    assert result["error"] == "coordinate_out_of_bounds" and result["injected"] is False
    assert len(l0.instances) == 1 and not l0.calls


@pytest.mark.parametrize("age", [91, -10, float("nan")])
def test_old_future_and_invalid_observation_times(tmp_path, l0, age):
    path = observe(tmp_path)
    rewrite_token(path, created_at=time.time() - age)
    result = step.execute(args(tmp_path, "act"))
    assert result["error"] in ("stale_observation", "invalid_observation")
    assert len(l0.instances) == 1 and not l0.calls


def test_age_rechecked_after_connect(tmp_path, l0, monkeypatch):
    path = observe(tmp_path)
    created = json.loads(path.read_text())["created_at"]
    times = iter([created + 1, created + 91])
    monkeypatch.setattr(step.time, "time", lambda: next(times))
    result = step.execute(args(tmp_path, "act"))
    assert result["error"] == "stale_observation" and not l0.calls


@pytest.mark.parametrize("field,value,error", [
    ("serial", "other", "device_mismatch"),
    ("transport", "shizuku", "device_mismatch"),
    ("shape", [121, 80, 3], "shape_mismatch"),
    ("foreground", {"package": "unknown", "activity": ""}, "unknown_foreground"),
])
def test_bad_token_bindings(tmp_path, l0, field, value, error):
    path = observe(tmp_path)
    rewrite_token(path, **{field: value})
    result = step.execute(args(tmp_path, "act"))
    assert result["error"] == error and not l0.calls


def test_modified_source_image_rejected(tmp_path, l0):
    path = observe(tmp_path)
    Path(json.loads(path.read_text())["image"]).write_bytes(b"modified")
    result = step.execute(args(tmp_path, "act"))
    assert result["error"] == "image_hash_mismatch" and not l0.calls


@pytest.mark.parametrize("change,error", [
    ("shape", "shape_mismatch"), ("foreground", "foreground_mismatch"),
    ("visual", "visual_mismatch"), ("black", "black_frame"),
    ("unknown", "unknown_foreground"), ("resolution", "resolution_mismatch"),
    ("unstable_foreground", "foreground_changed"),
])
def test_fresh_state_mismatch_blocks_injection(tmp_path, l0, change, error):
    observe(tmp_path)
    if change == "shape":
        l0.frame = np.full((121, 80, 3), 150, np.uint8)
    elif change == "foreground":
        l0.foregrounds = [ForegroundApp("org.example.other", ".Other")]
    elif change == "unstable_foreground":
        l0.foregrounds = [FG, ForegroundApp("org.example.other", ".Other")]
    elif change == "visual":
        l0.frame = np.random.default_rng(99).integers(20, 240, l0.frame.shape, dtype=np.uint8)
        assert step.hamming_distance(step.compute_phash64(l0.frame),
                                     step.compute_phash64(cv2.imread(str(tmp_path / "before.png")))) > 4
    elif change == "black":
        l0.frame[:] = 0
    elif change == "unknown":
        l0.foregrounds = [ForegroundApp("unknown")]
    else:
        l0.resolution = (1080, 2400)
    result = step.execute(args(tmp_path, "act"))
    assert result["error"] == error and not l0.calls
    assert l0.instances[-1][0].stopped


@pytest.mark.parametrize("mode", ["none", "cached", "during"])
def test_missing_or_old_post_action_frame_is_unknown_and_consumed(tmp_path, l0, mode):
    token = observe(tmp_path)
    l0.post_mode = mode
    result = step.execute(args(tmp_path, "act"))
    assert result["injected"] is True and result["verification"] == "unknown"
    assert result["error"] == "no_fresh_post_action_frame"
    assert result["image"] is None and not (tmp_path / "after.png").exists()
    pytest_check_consumed(token)
    again = step.execute(args(tmp_path, "act"))
    assert again["error"] == "observation_consumed" and len(l0.calls) == 1


def test_skip_frame_during_injection_then_save_fresh(tmp_path, l0):
    observe(tmp_path)
    l0.post_mode = "during_then_fresh"
    result = step.execute(args(tmp_path, "act"))
    assert result["verification"] == "observed" and len(l0.calls) == 1
    assert l0.instances[-1][0].post_count == 2


def test_socket_failure_is_unknown_no_replay(tmp_path, l0):
    observe(tmp_path)
    l0.inject_error = True
    result = step.execute(args(tmp_path, "act"))
    assert result["injected"] is None and result["verification"] == "unknown"
    assert "private" not in json.dumps(result)
    assert step.execute(args(tmp_path, "act"))["error"] == "observation_consumed"
    assert len(l0.calls) == 1 and l0.instances[-1][0].stopped


def test_successful_action_consumed_even_with_another_output(tmp_path, l0):
    path = observe(tmp_path)
    assert step.execute(args(tmp_path, "act"))["injected"] is True
    result = step.execute(args(tmp_path, "act", out=str(tmp_path / "other.png")))
    assert result["error"] == "observation_consumed" and len(l0.calls) == 1
    copied = tmp_path / "copied.json"
    copied.write_bytes(path.read_bytes())
    result = step.execute(args(tmp_path, "act", observation=str(copied), out=str(tmp_path / "other.png")))
    assert result["error"] == "observation_path_mismatch" and len(l0.calls) == 1


@pytest.mark.parametrize("description", ["send message", "删除", "enter password"])
def test_guard_keywords_block_and_cannot_confirm(tmp_path, l0, description):
    observe(tmp_path)
    result = step.execute(args(tmp_path, "act", description=description))
    assert result["error"] == "action_blocked" and not l0.calls


def test_red_zone_blocks_with_benign_description(tmp_path, l0):
    l0.foregrounds = [ForegroundApp("com.bank.example", ".Main")]
    observe(tmp_path)
    result = step.execute(args(tmp_path, "act"))
    assert result["error"] == "action_blocked" and not l0.calls


def test_guard_callback_always_false(tmp_path, l0, monkeypatch):
    observe(tmp_path)
    def check(self, fg, action_desc, ocr_text="", confirm_callback=None):
        assert confirm_callback("sensitive content") is False
        return False, None
    monkeypatch.setattr(SafetyGuard, "check_action", check)
    assert step.execute(args(tmp_path, "act"))["error"] == "action_blocked"
    assert not l0.calls


@pytest.mark.parametrize("which", ["start", "initial_timeout", "black", "unknown", "save"])
def test_observe_failures_always_stop(tmp_path, l0, monkeypatch, which):
    if which == "start":
        l0.start_error = True
    elif which == "initial_timeout":
        l0.no_initial = True
    elif which == "black":
        l0.frame[:] = 0
    elif which == "unknown":
        l0.foregrounds = [ForegroundApp("unknown")]
    else:
        monkeypatch.setattr(step.cv2, "imencode", lambda *a: (False, None))
    result = step.execute(args(tmp_path))
    assert "error" in result and result["injected"] is False
    assert result["verification"] == "unknown" and l0.instances[-1][0].stopped
    assert not (tmp_path / "before.png.json").exists() and not l0.calls


@pytest.mark.parametrize("failure", ["black", "unknown_foreground", "save"])
def test_post_action_failures_remain_consumed(tmp_path, l0, monkeypatch, failure):
    path = observe(tmp_path)
    if failure == "black":
        l0.post_frame = np.zeros_like(l0.frame)
    elif failure == "unknown_foreground":
        l0.foregrounds = [FG, FG, ForegroundApp("unknown")]
    else:
        monkeypatch.setattr(step.cv2, "imencode", lambda *a: (False, None))
    result = step.execute(args(tmp_path, "act"))
    assert result["injected"] is True and result["verification"] == "unknown"
    pytest_check_consumed(path)
    assert len(l0.calls) == 1 and l0.instances[-1][0].stopped


def test_stop_error_does_not_hide_injection(tmp_path, l0):
    observe(tmp_path)
    l0.stop_error = True
    result = step.execute(args(tmp_path, "act"))
    assert result["injected"] is True and result["cleanup"] == "unknown"


@pytest.mark.parametrize("timeout", [0, -1, 11, float("nan")])
def test_invalid_timeout_no_transport(tmp_path, l0, timeout):
    assert step.execute(args(tmp_path, timeout=timeout))["error"] == "invalid_timeout"
    assert not l0.instances


def test_explicit_serial_required_and_shizuku_supported(tmp_path, l0):
    assert step.execute(args(tmp_path, serial=None))["error"] == "explicit_adb_serial_required"
    assert not l0.instances
    result = step.execute(args(tmp_path, transport="shizuku", serial=None))
    assert result["verification"] == "observed"
    token = json.loads(Path(result["observation"]).read_text())
    assert token["transport"] == "shizuku" and token["serial"] is None


def test_cli_surface_and_json(tmp_path, l0, capsys):
    assert step.main(["observe", "--transport", "adb", "--serial", "fake-serial",
                      "--out", str(tmp_path / "before.png")]) == 0
    assert json.loads(capsys.readouterr().out)["verification"] == "observed"
    for extra in (["--confirm-sensitive"], ["--key", "66"], ["--input", "text"]):
        with pytest.raises(SystemExit):
            step.parser().parse_args(["act", "tap", "--transport", "adb", "--serial", "fake-serial",
                                      "--out", "ignored.png", "--observation", "ignored.json",
                                      "--description", "open article"] + extra)
    assert "SafetyGuard" in step.parser().format_help()
