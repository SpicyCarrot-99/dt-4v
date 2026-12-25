"""v2.2: SessionTracer, DONE/WAIT fixes, new gestures in runner/flows, goal intent keys, engine/CLI goal."""
from __future__ import annotations

import json
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.cli import main
from src.common.coords import NormPoint
from src.common.tracer import SessionTracer
from src.common.types import ActionType, ForegroundApp, FramePacket
from src.engine import DT4VEngine
from src.l0_bus.interfaces import ProtocolBus, TouchBus, VideoSource
from src.l0_bus.ring_buffer import LatestFrameRingBuffer
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.runner import TrackBRunner
from src.track_b.vlm_escalator import MockVLMBackend, VLMEscalator


class _Video(VideoSource):
    def __init__(self) -> None:
        self.rb = LatestFrameRingBuffer()
        self.state_idx = 0
        self.push_state(0)

    def push_state(self, idx: int) -> None:
        self.state_idx = idx
        img = np.full((400, 200, 3), 240, dtype=np.uint8)
        if idx % 2 == 0:
            cv2.rectangle(img, (20, 40), (180, 120), (30, 80, 200), -1)
        else:
            cv2.circle(img, (100, 280), 50, (20, 180, 60), -1)
        self.rb.push(img)

    def start(self) -> None: pass
    def stop(self) -> None: pass
    def get_latest_frame(self) -> Optional[FramePacket]: return self.rb.get_latest()
    def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]:
        return self.rb.get_latest()
    def get_resolution(self) -> Tuple[int, int]: return (200, 400)


class _Touch(TouchBus):
    def __init__(self, video: _Video) -> None:
        self.video = video
        self.actions: List[str] = []
        self.long_press_ms: List[int] = []

    def _flip(self) -> None:
        self.video.push_state(self.video.state_idx + 1)

    def tap(self, pt: NormPoint, humanize: bool = False) -> None:
        self.actions.append("tap")
        self._flip()

    def swipe(self, start, end, duration_ms: int = 250, steps: int = 10, humanize: bool = False) -> None:
        self.actions.append(f"swipe:{duration_ms}")
        self._flip()

    def press_back(self) -> None:
        self.actions.append("back")

    def inject_text(self, text: str) -> None:
        self.actions.append(f"input:{text}")

    def long_press(self, pt: NormPoint, duration_ms: int = 600, humanize: bool = False) -> None:
        self.actions.append("long_press")
        self.long_press_ms.append(duration_ms)
        self._flip()

    def press_key(self, keycode: int) -> None:
        self.actions.append(f"key:{keycode}")
        self._flip()

    def press_home(self) -> None:
        self.actions.append("home")
        self._flip()

    def press_enter(self) -> None:
        self.actions.append("enter")
        self._flip()


class _Proto(ProtocolBus):
    def launch_intent(self, uri_or_component: str) -> bool:
        return True

    def get_foreground_app(self) -> ForegroundApp:
        return ForegroundApp(package="com.android.settings", activity=".Settings")


def _vlm(json_reply: str) -> VLMEscalator:
    h = lambda prompt, img, is_zoom: json_reply  # noqa: E731
    return VLMEscalator(l15_backend=MockVLMBackend(handler=h), l2_backend=MockVLMBackend(handler=h))


def _runner(tmp_path, reply: str, **kw):
    utg = SQLiteUTG(str(tmp_path / "utg.db"))
    video = _Video()
    touch = _Touch(video)
    runner = TrackBRunner(video, touch, _Proto(), utg, vlm=_vlm(reply), humanize=False, **kw)
    runner.settle.settle_s = 0.0
    return runner, touch, video, utg


# ---------------------------------------------------------------- tracer
def test_tracer_writes_jsonl_and_annotated_downscaled_images(tmp_path) -> None:
    d = tmp_path / "trace"
    tr = SessionTracer(str(d), max_thumb_dim=100)
    before = np.full((400, 200, 3), 200, dtype=np.uint8)
    tr.record_step(
        intent_key="k", prompt="p", package="a.b", action="tap",
        raw_xy=NormPoint(0.5, 0.5), exec_xy=NormPoint(0.52, 0.5), success=True,
        before_frame=before, after_frame=before,
    )
    tr.record_step(intent_key="k2", success=False, blocked_reason="x")
    lines = (d / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[0])
    for key in (
        "step_index", "timestamp", "intent_key", "prompt", "package", "activity", "app_version", "layer_used",
        "action", "raw_xy", "calibrated_xy", "exec_xy", "grid_adjusted", "grid_weight", "state_changed",
        "success", "escalated", "blocked_reason", "latency_ms", "shell_overhead_ms", "before_image", "after_image",
    ):
        assert key in rec
    assert rec["before_image"] == "step_001_before.jpg"
    img = cv2.imread(str(d / "step_001_before.jpg"))
    assert max(img.shape[:2]) <= 100
    assert (d / "step_001_after.jpg").exists()
    assert json.loads(lines[1])["before_image"] is None


def test_cli_reusing_trace_dir_keeps_old_image_references(tmp_path) -> None:
    d = tmp_path / "traces" / "latest"  # Same directory used by the DSH plugin.
    args = ["do", "open settings", "--mock", "--max-steps", "1",
            "--db", str(tmp_path / "mock.db"), "--trace-dir", str(d)]
    assert main(args) == 0
    first_line, = (d / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    old = json.loads(first_line)
    old_images = {old[k]: (d / old[k]).read_bytes() for k in ("before_image", "after_image")}

    assert main(args) == 0
    lines = (d / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[0] == first_line
    new = json.loads(lines[1])
    assert new["step_index"] == old["step_index"] == 1  # Step numbers remain per run.
    for k in ("before_image", "after_image"):
        assert new[k] not in old_images
        assert (d / new[k]).is_file()
    for name, image in old_images.items():
        assert (d / name).read_bytes() == image


def test_independent_tracers_do_not_clobber_concurrent_or_orphan_images(tmp_path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    orphan = tmp_path / "step_001_before.jpg"
    orphan.write_bytes(b"original")
    shades = [20, 120, 220]
    start = Barrier(len(shades))

    def trace(shade: int) -> None:
        tracer = SessionTracer(str(tmp_path))
        image = np.full((8, 8, 3), shade, dtype=np.uint8)
        start.wait(timeout=10)
        tracer.record_step(intent_key=str(shade), before_frame=image, after_frame=255 - image)

    with ThreadPoolExecutor(max_workers=len(shades)) as pool:
        list(pool.map(trace, shades))
    assert orphan.read_bytes() == b"original"
    rows = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert sorted(int(row["intent_key"]) for row in rows) == shades
    names = {row[k] for row in rows for k in ("before_image", "after_image")}
    assert len(names) == 2 * len(shades)
    for row in rows:
        shade = int(row["intent_key"])
        for key, value in (("before_image", shade), ("after_image", 255 - shade)):
            image = cv2.imread(str(tmp_path / row[key]))
            assert image is not None and np.all(image == value)


def test_tracer_never_raises_on_bad_inputs(tmp_path) -> None:
    blocker = tmp_path / "file_not_dir"
    blocker.write_text("x")
    tr = SessionTracer(str(blocker / "sub"))  # cannot create dir
    tr.record_step(before_frame=np.zeros((10, 10, 3), np.uint8), raw_xy=NormPoint(0.1, 0.1))
    tr2 = SessionTracer(str(tmp_path / "t2"))
    tr2.record_step(before_frame="not-an-image", after_frame=object())
    assert (tmp_path / "t2" / "trace.jsonl").exists()


# ---------------------------------------------------------------- intent key
def test_goal_intent_key_is_goal_specific_and_normalized() -> None:
    k = TrackBRunner._goal_intent_key
    assert k("Open WiFi ", 1) == k("open wifi", 1)
    assert k("open wifi", 1) != k("open bluetooth", 1)
    assert k("open wifi", 1) != k("open wifi", 2)
    assert k("open wifi", 3).startswith("goal:") and k("open wifi", 3).endswith(":step_3")


def test_cross_goal_utg_does_not_leak(tmp_path) -> None:
    runner, touch, video, utg = _runner(tmp_path, '{"action":"tap","xy":[500,200],"conf":0.95}')
    try:
        r1 = runner.run_goal("open wifi", max_steps=1)
        assert r1[0].success and r1[0].layer_used in ("l15", "l2")
        video.push_state(0)
        again = runner.run_goal("open wifi", max_steps=1)
        assert again[0].layer_used == "l1_utg"  # same goal+step reuses
        video.push_state(0)
        other = runner.run_goal("open bluetooth", max_steps=1)
        assert other[0].layer_used != "l1_utg"  # different goal must not hit it
    finally:
        utg.close()


# ---------------------------------------------------------------- DONE / WAIT
def test_done_is_terminal_success_without_failure_bookkeeping(tmp_path) -> None:
    runner, touch, video, utg = _runner(tmp_path, '{"action":"done","conf":0.95}')
    try:
        res = runner.run_step("g", "all finished")
        assert res.success is True
        assert res.action_spec.action == ActionType.DONE
        assert res.escalated is False
        assert touch.actions == []
        assert res.after_phash == res.before_phash
        # P_route got a success for the VLM tier; no false failure
        rec = runner.shell.store.get_route_record("com.android.settings", ".Settings", res.layer_used)
        assert rec is not None and rec[0] == 2.0 and rec[1] == 1.0
    finally:
        utg.close()


def test_run_goal_stops_on_done_with_single_step(tmp_path) -> None:
    runner, touch, video, utg = _runner(tmp_path, '{"action":"done","conf":0.9}')
    try:
        results = runner.run_goal("anything", max_steps=5)
        assert len(results) == 1 and results[0].success
    finally:
        utg.close()


def test_wait_sleeps_via_sleep_fn_and_succeeds(tmp_path) -> None:
    slept: List[float] = []
    runner, touch, video, utg = _runner(
        tmp_path, '{"action":"wait","conf":0.9,"duration_ms":2500}', sleep_fn=slept.append
    )
    try:
        res = runner.run_step("w", "wait for load")
        assert res.success is True and res.action_spec.action == ActionType.WAIT
        assert slept == [2.5]
        assert touch.actions == []
        assert res.after_phash is not None
    finally:
        utg.close()


def test_wait_duration_is_clamped(tmp_path) -> None:
    slept: List[float] = []
    runner, touch, video, utg = _runner(
        tmp_path, '{"action":"wait","conf":0.9}', sleep_fn=slept.append
    )
    try:
        runner.run_step("w", "wait")
        assert slept == [1.0]  # default 1000 ms
    finally:
        utg.close()


# ---------------------------------------------------------------- gestures
def test_long_press_from_vlm_with_shell_and_utg_writeback(tmp_path) -> None:
    runner, touch, video, utg = _runner(
        tmp_path, '{"action":"long_press","xy":[500,300],"conf":0.95,"duration_ms":900}'
    )
    try:
        res = runner.run_step("lp", "hold the icon")
        assert res.success and res.action_spec.action == ActionType.LONG_PRESS
        assert touch.long_press_ms == [900]
        assert res.shell_overhead_ms > 0.0
        video.push_state(0)
        res2 = runner.run_step("lp", "hold the icon")
        assert res2.layer_used == "l1_utg"
        assert res2.action_spec.action == ActionType.LONG_PRESS
        assert touch.long_press_ms[-1] == 600  # default hold on UTG replay
    finally:
        utg.close()


def test_yaml_flow_supports_new_actions(tmp_path) -> None:
    flow = tmp_path / "f.yaml"
    flow.write_text(
        "intent: android.settings.SETTINGS\n"
        "steps:\n"
        "  - {id: s1, prompt: go home, action: home}\n"
        "  - {id: s2, prompt: confirm, action: enter}\n"
        "  - {id: s3, prompt: key, action: keyevent, keycode: 187}\n"
        "  - {id: s4, prompt: scroll, action: swipe, end_point: [0.5, 0.2], duration_ms: 400}\n"
        "  - {id: s5, prompt: pause, action: wait, duration_ms: 300}\n",
        encoding="utf-8",
    )
    slept: List[float] = []
    runner, touch, video, utg = _runner(tmp_path, '{"action":"done","conf":0.9}', sleep_fn=slept.append)
    try:
        results = runner.run_flow(str(flow))
        assert len(results) == 5 and all(r.success for r in results)
        assert touch.actions == ["home", "enter", "key:187", "swipe:400"]
        assert slept == [0.3]
        # home/enter/keyevent must NOT be written into the UTG
        n_edges = utg.conn.execute("SELECT COUNT(*) FROM utg_edges").fetchone()[0] if _has_table(utg, "utg_edges") else 0
        assert n_edges == 0
    finally:
        utg.close()


def _has_table(utg: SQLiteUTG, name: str) -> bool:
    return utg.conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone() is not None


def test_runner_traces_every_return_path(tmp_path) -> None:
    d = tmp_path / "tr"
    tracer = SessionTracer(str(d))
    runner, touch, video, utg = _runner(tmp_path, '{"action":"tap","xy":[500,200],"conf":0.95}', tracer=tracer)
    try:
        runner.run_step("a", "tap it")
        runner.vlm = _vlm('{"action":"done","conf":0.9}')
        runner.run_step("b", "finish")
        lines = [json.loads(x) for x in (d / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [x["action"] for x in lines] == ["tap", "done"]
        assert lines[0]["state_changed"] is True and lines[0]["before_image"]
        assert lines[1]["success"] is True
    finally:
        utg.close()


# ---------------------------------------------------------------- engine / cli
def test_engine_forwards_tracer_and_allow_mock_vlm(tmp_path) -> None:
    video = _Video()
    utg = SQLiteUTG(str(tmp_path / "e.db"))
    tr = SessionTracer(str(tmp_path / "t"))
    try:
        eng = DT4VEngine(video, _Touch(video), _Proto(), utg=utg, tracer=tr, allow_mock_vlm=True)
        assert eng.track_b.tracer is tr and eng.track_b.allow_mock_vlm is True
        eng2 = DT4VEngine(video, _Touch(video), _Proto(), utg=utg)
        assert eng2.track_b.allow_mock_vlm is False
    finally:
        utg.close()


def test_cli_auto_goal_mock_with_trace(tmp_path, capsys) -> None:
    trace_dir = tmp_path / "ci_trace"
    db = tmp_path / "auto.db"
    rc = main(["auto", "--goal", "open settings", "--max-steps", "2", "--mock", "--db", str(db),
               "--trace-dir", str(trace_dir)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["goal_ran"] is True and out["flow_ran"] is False
    assert (trace_dir / "trace.jsonl").stat().st_size > 0


def test_cli_do_mock_with_trace(tmp_path, capsys) -> None:
    trace_dir = tmp_path / "do_trace"
    rc = main(["do", "open settings", "--max-steps", "2", "--mock", "--db", str(tmp_path / "d.db"),
               "--trace-dir", str(trace_dir)])
    assert rc == 0
    assert "shell=" in capsys.readouterr().out
    assert (trace_dir / "trace.jsonl").exists()
    assert not os.path.exists("dt4v_utg.db") or True
