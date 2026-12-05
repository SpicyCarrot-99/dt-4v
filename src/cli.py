"""DT-4V Command Line Interface (no web frontend, clean Python CLI)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional, Tuple

import cv2
import numpy as np

from src.common.coords import NormBox, NormPoint
from src.common.env import load_dotenv_file
from src.common.types import ForegroundApp, FramePacket, TrackMode
from src.engine import DT4VEngine, cli_confirm_callback
from src.guardrails.safety import SafetyGuard
from src.l0_bus.factory import create_l0_bus, resolve_transport
from src.l0_bus.interfaces import ProtocolBus, TouchBus, VideoSource
from src.l0_bus.protocol_bridge import AdbProtocolBridge
from src.l0_bus.ring_buffer import LatestFrameRingBuffer
from src.l0_bus.scrcpy_pipe import probe_l0_environment
from src.l0_bus.shizuku_bus import probe_shizuku_environment
from src.track_a.realtime_loop import OpenCVTemplateDetector, RealtimePixelLoop, YoloV11OnnxDetector
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.runner import TrackBRunner
from src.track_b.vlm_escalator import VLMEscalator


class _MockVideoSource(VideoSource):
    def __init__(self, w: int = 1080, h: int = 2400) -> None:
        self.w, self.h = w, h
        self.buf = LatestFrameRingBuffer()
        self._step = 0
        self._push_synthetic(0)

    def _push_synthetic(self, seed: int) -> None:
        img = np.full((self.h, self.w, 3), 240, dtype=np.uint8)
        cv2.rectangle(img, (80, 200 + (seed % 5) * 180), (1000, 320 + (seed % 5) * 180), (40 + seed * 30, 120, 210), -1)
        self.buf.push(img, source="mock")

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def get_latest_frame(self) -> Optional[FramePacket]:
        return self.buf.get_latest()

    def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]:
        pkt = self.buf.get_latest()
        if pkt is not None and pkt.seq > after_seq:
            return pkt
        self._step += 1
        self._push_synthetic(self._step)
        return self.buf.get_latest()

    def get_resolution(self) -> Tuple[int, int]:
        return self.w, self.h


class _MockTouchBus(TouchBus):
    def __init__(self, video: _MockVideoSource) -> None:
        self.video = video
        self.actions: list[str] = []

    def tap(self, pt: NormPoint, humanize: bool = False) -> None:
        self.actions.append(f"tap@{pt.to_grid1000()}")
        self.video._step += 1
        self.video._push_synthetic(self.video._step)

    def swipe(self, start: NormPoint, end: NormPoint, duration_ms: int = 250, steps: int = 10, humanize: bool = False) -> None:
        self.actions.append(f"swipe@{start.to_grid1000()}->{end.to_grid1000()}")
        self.video._step += 1
        self.video._push_synthetic(self.video._step)

    def press_back(self) -> None:
        self.actions.append("back")
        self.video._step += 1
        self.video._push_synthetic(self.video._step)

    def inject_text(self, text: str) -> None:
        self.actions.append(f"input:{text}")
        self.video._step += 1
        self.video._push_synthetic(self.video._step)


class _MockProtocolBus(ProtocolBus):
    def launch_intent(self, uri_or_component: str) -> bool:
        return True

    def get_foreground_app(self) -> ForegroundApp:
        return ForegroundApp(package="com.android.settings", activity=".Settings")


def cmd_probe() -> int:
    rep = probe_l0_environment()
    vlm = VLMEscalator()
    out = dict(rep.__dict__)
    out["recommended_transport"] = resolve_transport("auto")
    out["shizuku"] = probe_shizuku_environment()
    out["vlm_l15_configured"] = vlm.is_l15_configured
    out["vlm_l2_configured"] = vlm.is_l2_configured
    if rep.devices:
        fg = AdbProtocolBridge(serial=rep.devices[0]).get_foreground_app()
        out["foreground_app"] = f"{fg.package}/{fg.activity}"
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def cmd_run_flow(
    flow_path: str,
    db_path: str,
    mock: bool,
    serial: Optional[str],
    humanize: bool,
    transport: str,
    allow_mock_vlm: bool = False,
) -> int:
    utg = SQLiteUTG(db_path)
    try:
        if mock:
            video = _MockVideoSource()
            touch = _MockTouchBus(video)
            proto = _MockProtocolBus()
            runner = TrackBRunner(
                video, touch, proto, utg, confirm_callback=cli_confirm_callback, humanize=False, allow_mock_vlm=True
            )
            runner.settle.settle_s = 0.0
            results = runner.run_flow(flow_path)
        else:
            video, touch, proto, _ = create_l0_bus(transport=transport, serial=serial)
            video.start()
            try:
                runner = TrackBRunner(
                    video,
                    touch,
                    proto,
                    utg,
                    confirm_callback=cli_confirm_callback,
                    humanize=humanize,
                    allow_mock_vlm=allow_mock_vlm,
                )
                results = runner.run_flow(flow_path)
            finally:
                video.stop()

        for i, r in enumerate(results, 1):
            pt_str = str(r.action_spec.point.to_grid1000()) if r.action_spec and r.action_spec.point else "-"
            print(
                f"[Step {i}] success={r.success} layer={r.layer_used} pt={pt_str} "
                f"latency={r.latency_ms:.1f}ms escalated={r.escalated} blocked={r.blocked_reason or 'none'}"
            )
        return 0
    finally:
        utg.close()


def cmd_do(
    goal: str,
    max_steps: int,
    db_path: str,
    mock: bool,
    serial: Optional[str],
    humanize: bool,
    transport: str,
    allow_mock_vlm: bool = False,
) -> int:
    utg = SQLiteUTG(db_path)
    try:
        if mock:
            video = _MockVideoSource()
            touch = _MockTouchBus(video)
            proto = _MockProtocolBus()
            runner = TrackBRunner(
                video, touch, proto, utg, confirm_callback=cli_confirm_callback, humanize=False, allow_mock_vlm=True
            )
            runner.settle.settle_s = 0.0
            results = runner.run_goal(goal, max_steps=max_steps)
        else:
            video, touch, proto, _ = create_l0_bus(transport=transport, serial=serial)
            video.start()
            try:
                runner = TrackBRunner(
                    video,
                    touch,
                    proto,
                    utg,
                    confirm_callback=cli_confirm_callback,
                    humanize=humanize,
                    allow_mock_vlm=allow_mock_vlm,
                )
                results = runner.run_goal(goal, max_steps=max_steps)
            finally:
                video.stop()

        for i, r in enumerate(results, 1):
            pt_str = str(r.action_spec.point.to_grid1000()) if r.action_spec and r.action_spec.point else "-"
            print(
                f"[Goal Step {i}] success={r.success} layer={r.layer_used} pt={pt_str} "
                f"latency={r.latency_ms:.1f}ms blocked={r.blocked_reason or 'none'}"
            )
        return 0
    finally:
        utg.close()


def cmd_track_a(
    template: Optional[str],
    onnx_model: Optional[str],
    roi_vals: list[float],
    hz: float,
    cooldown: float,
    cycles: int,
    mock: bool,
    serial: Optional[str],
    transport: str,
) -> int:
    roi = NormBox(*roi_vals)
    if onnx_model:
        detector = YoloV11OnnxDetector(onnx_model)
    elif template:
        tmpl = cv2.imread(template)
        if tmpl is None:
            raise FileNotFoundError(f"Template not found: {template}")
        detector = OpenCVTemplateDetector(tmpl)
    else:
        # Synthetic self-test template for quick bench
        synth = np.zeros((40, 40, 3), dtype=np.uint8)
        detector = OpenCVTemplateDetector(synth)

    if mock:
        video = _MockVideoSource()
        touch = _MockTouchBus(video)
        loop = RealtimePixelLoop(video, touch, detector, roi=roi, target_hz=hz, cooldown_s=cooldown)
        stats = loop.run(max_cycles=cycles)
    else:
        video, touch, _, _ = create_l0_bus(transport=transport, serial=serial)
        video.start()
        try:
            video.wait_for_frame(after_seq=0, timeout=2.0)
            loop = RealtimePixelLoop(
                video, touch, detector, roi=roi, target_hz=hz, cooldown_s=cooldown, safety_guard=SafetyGuard()
            )
            stats = loop.run(max_cycles=cycles)
        finally:
            video.stop()

    print(json.dumps(stats, indent=2))
    return 0


def cmd_auto(
    flow_path: Optional[str], cycles: int, mock: bool, serial: Optional[str], db_path: str, transport: str
) -> int:
    utg = SQLiteUTG(db_path)
    try:
        if mock:
            video = _MockVideoSource()
            touch = _MockTouchBus(video)
            proto = _MockProtocolBus()
            eng = DT4VEngine(video, touch, proto, utg=utg, humanize=False)
            eng.track_b.settle.settle_s = 0.0
            res = eng.run_auto(max_cycles=cycles, flow_path=flow_path, force_track=TrackMode.TRACK_B if flow_path else None)
        else:
            video, touch, proto, _ = create_l0_bus(transport=transport, serial=serial)
            video.start()
            try:
                eng = DT4VEngine(video, touch, proto, utg=utg)
                res = eng.run_auto(max_cycles=cycles, flow_path=flow_path)
            finally:
                video.stop()
        print(json.dumps(res, indent=2))
        return 0
    finally:
        utg.close()


def cmd_snapshot(out_path: str, serial: Optional[str], transport: str) -> int:
    video, _, _, _ = create_l0_bus(transport=transport, serial=serial, max_fps=30)
    video.start()
    try:
        pkt = video.wait_for_frame(after_seq=0, timeout=3.0)
        if pkt is None:
            raise RuntimeError("Timed out waiting for live scrcpy frame.")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cv2.imwrite(out_path, pkt.frame)
        print(json.dumps({"saved": out_path, "shape": list(pkt.frame.shape), "seq": pkt.seq}))
        return 0
    finally:
        video.stop()


def main(argv: Optional[list[str]] = None) -> int:
    load_dotenv_file()
    parser = argparse.ArgumentParser(prog="dt4v", description="DT-4V Android Vision Control Engine CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("probe", help="Probe local Python, ADB, scrcpy, Shizuku, CUDA/ONNX, and VLM status")

    p_flow = sub.add_parser("run-flow", help="Run a compiled YAML flow on Track B")
    p_flow.add_argument("flow", help="Path to YAML flow file")
    p_flow.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG path")
    p_flow.add_argument("--serial", default=None, help="ADB device serial")
    p_flow.add_argument("--transport", choices=["auto", "adb", "shizuku"], default="auto", help="L0 transport")
    p_flow.add_argument("--mock", action="store_true", help="Run offline with synthetic mock L0 bus")
    p_flow.add_argument("--allow-mock-vlm", action="store_true", help="Allow mock VLM fallback on live device")
    p_flow.add_argument("--no-humanize", action="store_true", help="Disable humanize jitter")

    p_do = sub.add_parser("do", help="Execute a natural language goal on the device")
    p_do.add_argument("goal", help="Natural language instruction")
    p_do.add_argument("--max-steps", type=int, default=5, help="Max steps")
    p_do.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG path")
    p_do.add_argument("--serial", default=None, help="ADB device serial")
    p_do.add_argument("--transport", choices=["auto", "adb", "shizuku"], default="auto", help="L0 transport")
    p_do.add_argument("--mock", action="store_true", help="Run offline with synthetic mock L0 bus")
    p_do.add_argument("--allow-mock-vlm", action="store_true", help="Allow mock VLM fallback on live device")
    p_do.add_argument("--no-humanize", action="store_true", help="Disable humanize jitter")

    p_ta = sub.add_parser("track-a", help="Run Track A 20-30Hz real-time pixel loop")
    p_ta.add_argument("--template", default=None, help="Template PNG path")
    p_ta.add_argument("--onnx", default=None, help="YOLOv11n ONNX model path")
    p_ta.add_argument("--roi", nargs=4, type=float, default=[0.0, 0.0, 1.0, 1.0], help="Normalized ROI x1 y1 x2 y2")
    p_ta.add_argument("--hz", type=float, default=25.0, help="Target loop frequency (Hz)")
    p_ta.add_argument("--cooldown", type=float, default=0.35, help="Tap cooldown seconds")
    p_ta.add_argument("--cycles", type=int, default=30, help="Max cycles to run")
    p_ta.add_argument("--serial", default=None, help="ADB device serial")
    p_ta.add_argument("--transport", choices=["auto", "adb", "shizuku"], default="auto", help="L0 transport")
    p_ta.add_argument("--mock", action="store_true", help="Run offline with synthetic mock L0 bus")

    p_auto = sub.add_parser("auto", help="Run unified Dual-Track Arbitrator engine")
    p_auto.add_argument("--flow", default=None, help="Optional Track B YAML flow")
    p_auto.add_argument("--cycles", type=int, default=10, help="Max cycles")
    p_auto.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG path")
    p_auto.add_argument("--serial", default=None, help="ADB device serial")
    p_auto.add_argument("--transport", choices=["auto", "adb", "shizuku"], default="auto", help="L0 transport")
    p_auto.add_argument("--mock", action="store_true", help="Run offline with synthetic mock L0 bus")

    p_snap = sub.add_parser("snapshot", help="Capture one live frame via scrcpy (zero screencap)")
    p_snap.add_argument("--out", default="snapshot.png", help="Output PNG path")
    p_snap.add_argument("--serial", default=None, help="ADB device serial")
    p_snap.add_argument("--transport", choices=["auto", "adb", "shizuku"], default="auto", help="L0 transport")

    args = parser.parse_args(argv)
    if args.cmd == "probe":
        return cmd_probe()
    if args.cmd == "run-flow":
        return cmd_run_flow(
            args.flow, args.db, args.mock, args.serial, not args.no_humanize, args.transport, args.allow_mock_vlm
        )
    if args.cmd == "do":
        return cmd_do(
            args.goal,
            args.max_steps,
            args.db,
            args.mock,
            args.serial,
            not args.no_humanize,
            args.transport,
            args.allow_mock_vlm,
        )
    if args.cmd == "track-a":
        return cmd_track_a(
            args.template, args.onnx, args.roi, args.hz, args.cooldown, args.cycles, args.mock, args.serial, args.transport
        )
    if args.cmd == "auto":
        return cmd_auto(args.flow, args.cycles, args.mock, args.serial, args.db, args.transport)
    if args.cmd == "snapshot":
        return cmd_snapshot(args.out, args.serial, args.transport)
    return 1


if __name__ == "__main__":
    sys.exit(main())
