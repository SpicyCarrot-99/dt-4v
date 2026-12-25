"""DT-4V Command Line Interface (no web frontend, clean Python CLI)."""
from __future__ import annotations

import argparse
import base64
import importlib
import importlib.util
import json
import os
import sys
from typing import Any, List, Optional, Tuple

from src.common import FlowLaunchError
from src.common.env import is_vlm_env_configured, load_dotenv_file


def _probe_python_packages() -> List[str]:
    required = ["cv2", "numpy", "yaml", "PIL", "openai"]
    missing = []
    for mod in required:
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(mod)
    return missing


def _make_mock_bus():
    import cv2
    import numpy as np
    from src.common.coords import NormPoint
    from src.common.types import ForegroundApp, FramePacket
    from src.l0_bus.interfaces import ProtocolBus, TouchBus, VideoSource
    from src.l0_bus.ring_buffer import LatestFrameRingBuffer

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

        def start(self) -> None: pass
        def stop(self) -> None: pass
        def get_latest_frame(self) -> Optional[FramePacket]: return self.buf.get_latest()

        def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]:
            pkt = self.buf.get_latest()
            if pkt is not None and pkt.seq > after_seq:
                return pkt
            self._step += 1
            self._push_synthetic(self._step)
            return self.buf.get_latest()

        def get_resolution(self) -> Tuple[int, int]: return self.w, self.h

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

        def long_press(self, pt: NormPoint, duration_ms: int = 600, humanize: bool = False) -> None:
            self.actions.append(f"long_press@{pt.to_grid1000()}:{duration_ms}ms")
            self.video._step += 1
            self.video._push_synthetic(self.video._step)

        def press_key(self, keycode: int) -> None:
            self.actions.append(f"key:{keycode}")
            self.video._step += 1
            self.video._push_synthetic(self.video._step)

        def press_home(self) -> None:
            self.actions.append("home")
            self.video._step += 1
            self.video._push_synthetic(self.video._step)

        def press_enter(self) -> None:
            self.actions.append("enter")
            self.video._step += 1
            self.video._push_synthetic(self.video._step)

        def inject_text(self, text: str) -> None:
            self.actions.append(f"input:{text}")
            self.video._step += 1
            self.video._push_synthetic(self.video._step)

    class _MockProtocolBus(ProtocolBus):
        def get_foreground_app_fresh(self) -> ForegroundApp: return self.get_foreground_app()
        def launch_intent(self, uri_or_component: str) -> bool: return True
        def get_foreground_app(self) -> ForegroundApp: return ForegroundApp(package="com.android.settings", activity=".Settings")

    video = _MockVideoSource()
    return video, _MockTouchBus(video), _MockProtocolBus()


def cmd_probe() -> int:
    from src.l0_bus.factory import resolve_transport
    from src.l0_bus.protocol_bridge import AdbProtocolBridge
    from src.l0_bus.scrcpy_pipe import probe_l0_environment
    from src.l0_bus.shizuku_bus import probe_shizuku_environment

    rep = probe_l0_environment()
    shizuku = probe_shizuku_environment()
    rec = resolve_transport("auto")
    missing_pkgs = _probe_python_packages()
    l15_ok = is_vlm_env_configured("DT4V_L15")
    l2_ok = is_vlm_env_configured("DT4V_L2")
    decoder_ready = bool(shizuku.get("pyav_available") or shizuku.get("ffmpeg_path"))
    ocr_available = importlib.util.find_spec("rapidocr_onnxruntime") is not None

    adb_ready = bool(rep.adb_path and rep.devices and rep.scrcpy_server_path)
    shizuku_ready = bool(shizuku.get("rish_ready") and shizuku.get("scrcpy_server_path"))
    transport_ready = (shizuku_ready if rec == "shizuku" else adb_ready) and decoder_ready and (len(missing_pkgs) == 0)

    hints: List[str] = []
    if missing_pkgs:
        hints.append(f"Install missing Python packages ({', '.join(missing_pkgs)}): pip install -r requirements-android.txt")
    if rec == "shizuku" and not shizuku.get("rish_ready"):
        hints.append("Export rish & rish_shizuku.dex from Shizuku App into ~/.dsh/bin/")
    elif rec == "adb" and not rep.devices:
        if shizuku.get("on_android"):
            hints.append(
                "Run bash scripts/setup_android_dsh.sh, then pair/connect via Wireless Debugging loopback: "
                "adb pair 127.0.0.1:<pair_port> <code> && adb connect 127.0.0.1:<port>"
            )
        else:
            hints.append("Connect Android device with USB debugging or adb connect <ip>:5555")
    if not rep.scrcpy_server_path:
        hints.append("Install scrcpy or set DT4V_SCRCPY_SERVER=/path/to/scrcpy-server")
    if not decoder_ready:
        hints.append("Install H.264 decoder: apt-get install -y ffmpeg (or pip install av)")

    runtime_ok = len(missing_pkgs) == 0
    if rec == "shizuku":
        transport_cap = "ready" if shizuku.get("rish_ready") else "unavailable"
    elif rep.devices:
        transport_cap = "ready"
    elif rep.adb_path:
        transport_cap = "user_action_required"
    else:
        transport_cap = "unavailable"

    capabilities = {
        "runtime": "ready" if runtime_ok else "missing_dependencies",
        "transport": transport_cap,
        "decoder": "ready" if decoder_ready else "missing",
        "ocr": "ready" if ocr_available else "optional_missing",
        "agent_step": (
            "ready"
            if (transport_ready and (rec == "shizuku" or bool(rep.devices)))
            else ("available_after_connect" if (runtime_ok and decoder_ready and bool(rep.scrcpy_server_path)) else "unavailable")
        ),
        "autonomous_vlm": "ready" if (l15_ok or l2_ok) else "not_configured",
    }
    capability_reasons = {
        "runtime": "基础 Python 依赖就绪" if runtime_ok else f"缺少依赖: {', '.join(missing_pkgs)}",
        "transport": (
            f"{rec} 传输已连接"
            if transport_cap == "ready"
            else ("需要用户完成手机调试授权或无线调试配对/连接" if transport_cap == "user_action_required" else "未检测到可用 ADB/Shizuku 传输")
        ),
        "decoder": "H.264 解码器就绪" if decoder_ready else "缺少 PyAV 或 ffmpeg 解码器",
        "ocr": "RapidOCR 就绪" if ocr_available else "未安装 rapidocr-onnxruntime（YAML 文本锚点受限）",
        "agent_step": (
            "当前对话受保护单步桥就绪"
            if capabilities["agent_step"] == "ready"
            else ("设备连接并完成 scrcpy-server 准备后即可使用当前对话单步桥" if capabilities["agent_step"] == "available_after_connect" else "缺少基础运行时/解码器/scrcpy-server")
        ),
        "autonomous_vlm": "独立 VLM 已配置" if (l15_ok or l2_ok) else "未配置 DT4V_L15_* 或 DT4V_L2_*（独立自主模式受限；不影响当前对话单步接管）",
    }

    out: dict[str, Any] = dict(rep.__dict__)
    out["recommended_transport"] = rec
    out["shizuku"] = shizuku
    out["missing_packages"] = missing_pkgs
    out["decoder_ready"] = decoder_ready
    out["ocr_available"] = ocr_available
    out["transport_ready"] = transport_ready
    out["capabilities"] = capabilities
    out["capability_reasons"] = capability_reasons
    out["setup_hint"] = " | ".join(hints) if hints else "ready"
    out["vlm_l15_configured"] = l15_ok
    out["vlm_l2_configured"] = l2_ok
    if rep.devices:
        fg = AdbProtocolBridge(serial=rep.devices[0]).get_foreground_app()
        out["foreground_app"] = f"{fg.package}/{fg.activity}"
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def _make_confirm_cb(confirm_sensitive: bool):
    from src.engine import cli_confirm_callback
    if confirm_sensitive:
        return lambda _reason: True
    return cli_confirm_callback


def _make_tracer(trace_dir: Optional[str]):
    if not trace_dir:
        return None
    from src.common.tracer import SessionTracer

    return SessionTracer(trace_dir)


def _resolve_stable_device_id(
    proto: Any,
    video: Any,
    serial: Optional[str],
    resolved_transport: str,
) -> str:
    getter = getattr(proto, "get_device_id", None)
    if callable(getter):
        try:
            dev_id = getter()
            if dev_id:
                return str(dev_id)
        except Exception:
            pass
    if serial:
        if serial.startswith("127.0.0.1:"):
            return "local-adb"
        return str(serial)
    vid_name = getattr(video, "_device_name", "")
    if vid_name:
        return str(vid_name)
    return str(resolved_transport or "default")


def cmd_run_flow(
    flow_path: str,
    db_path: str,
    mock: bool,
    serial: Optional[str],
    humanize: bool,
    transport: str,
    allow_mock_vlm: bool = False,
    confirm_sensitive: bool = False,
    no_shell: bool = False,
    trace_dir: Optional[str] = None,
    strict_l1: bool = False,
) -> int:
    from src.l0_bus.factory import create_l0_bus
    from src.track_b.l1_utg import SQLiteUTG
    from src.track_b.runner import TrackBRunner

    utg = SQLiteUTG(db_path)
    cb = _make_confirm_cb(confirm_sensitive)
    tracer = _make_tracer(trace_dir)
    try:
        if mock:
            video, touch, proto = _make_mock_bus()
            runner = TrackBRunner(
                video,
                touch,
                proto,
                utg,
                confirm_callback=cb,
                humanize=False,
                allow_mock_vlm=True,
                enable_shell=not no_shell,
                tracer=tracer,
                strict_l1_gate=strict_l1,
            )
            runner.settle.settle_s = 0.0
            results = runner.run_flow(flow_path)
        else:
            video, touch, proto, resolved = create_l0_bus(transport=transport, serial=serial)
            video.start()
            try:
                device_id = _resolve_stable_device_id(proto, video, serial, resolved)
                runner = TrackBRunner(
                    video,
                    touch,
                    proto,
                    utg,
                    confirm_callback=cb,
                    humanize=humanize,
                    allow_mock_vlm=allow_mock_vlm,
                    device_id=device_id,
                    enable_shell=not no_shell,
                    app_version_provider=getattr(proto, "get_app_version", None),
                    tracer=tracer,
                    strict_l1_gate=strict_l1,
                )
                results = runner.run_flow(flow_path)
            finally:
                video.stop()

        for i, r in enumerate(results, 1):
            ev = {True: "verified", False: "not_verified", None: "unspecified"}[r.foreground_verified]
            pt_str = str(r.action_spec.point.to_grid1000()) if r.action_spec and r.action_spec.point else "-"
            print(
                f"[Step {i}] success={r.success} layer={r.layer_used} pt={pt_str} "
                f"latency={r.latency_ms:.1f}ms escalated={r.escalated} blocked={r.blocked_reason or 'none'} "
                f"shell={r.shell_overhead_ms:.2f}ms foreground_goal={ev}"
            )
        return 1 if any(r.foreground_verified is False for r in results) else 0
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
    confirm_sensitive: bool = False,
    no_shell: bool = False,
    trace_dir: Optional[str] = None,
    strict_l1: bool = False,
) -> int:
    from src.l0_bus.factory import create_l0_bus
    from src.track_b.l1_utg import SQLiteUTG
    from src.track_b.runner import TrackBRunner

    utg = SQLiteUTG(db_path)
    cb = _make_confirm_cb(confirm_sensitive)
    tracer = _make_tracer(trace_dir)
    try:
        if mock:
            video, touch, proto = _make_mock_bus()
            runner = TrackBRunner(
                video,
                touch,
                proto,
                utg,
                confirm_callback=cb,
                humanize=False,
                allow_mock_vlm=True,
                enable_shell=not no_shell,
                tracer=tracer,
                strict_l1_gate=strict_l1,
            )
            runner.settle.settle_s = 0.0
            results = runner.run_goal(goal, max_steps=max_steps)
        else:
            video, touch, proto, resolved = create_l0_bus(transport=transport, serial=serial)
            video.start()
            try:
                device_id = _resolve_stable_device_id(proto, video, serial, resolved)
                runner = TrackBRunner(
                    video,
                    touch,
                    proto,
                    utg,
                    confirm_callback=cb,
                    humanize=humanize,
                    allow_mock_vlm=allow_mock_vlm,
                    device_id=device_id,
                    enable_shell=not no_shell,
                    app_version_provider=getattr(proto, "get_app_version", None),
                    tracer=tracer,
                    strict_l1_gate=strict_l1,
                )
                results = runner.run_goal(goal, max_steps=max_steps)
            finally:
                video.stop()

        for i, r in enumerate(results, 1):
            pt_str = str(r.action_spec.point.to_grid1000()) if r.action_spec and r.action_spec.point else "-"
            print(
                f"[Goal Step {i}] success={r.success} layer={r.layer_used} pt={pt_str} "
                f"latency={r.latency_ms:.1f}ms blocked={r.blocked_reason or 'none'} "
                f"shell={r.shell_overhead_ms:.2f}ms"
            )
        return 0
    finally:
        utg.close()


def _build_track_a_detector(template: Optional[str], onnx_model: Optional[str]):
    import cv2
    import numpy as np
    from src.track_a.realtime_loop import OpenCVTemplateDetector, YoloV11OnnxDetector

    if onnx_model:
        return YoloV11OnnxDetector(onnx_model)
    if template:
        tmpl = cv2.imread(template)
        if tmpl is None:
            raise FileNotFoundError(f"Template not found: {template}")
        return OpenCVTemplateDetector(tmpl)
    return OpenCVTemplateDetector(np.zeros((40, 40, 3), dtype=np.uint8))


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
    policy_path: Optional[str] = None,
) -> int:
    from src.common.coords import NormBox
    from src.guardrails.safety import SafetyGuard
    from src.l0_bus.factory import create_l0_bus
    from src.track_a.policy import load_track_a_policy
    from src.track_a.realtime_loop import RealtimePixelLoop

    roi = NormBox(*roi_vals)
    policy = load_track_a_policy(policy_path) if policy_path else None
    detector = None if policy is not None else _build_track_a_detector(template, onnx_model)

    if mock:
        video, touch, _ = _make_mock_bus()
        loop = RealtimePixelLoop(video, touch, detector, roi=roi, target_hz=hz, cooldown_s=cooldown, policy=policy)
        stats = loop.run(max_cycles=cycles)
    else:
        video, touch, _, _ = create_l0_bus(transport=transport, serial=serial)
        video.start()
        try:
            video.wait_for_frame(after_seq=0, timeout=2.0)
            loop = RealtimePixelLoop(
                video, touch, detector, roi=roi, target_hz=hz, cooldown_s=cooldown, safety_guard=SafetyGuard(), policy=policy
            )
            stats = loop.run(max_cycles=cycles)
        finally:
            video.stop()

    if loop.stop_reason:
        stats["stop_reason"] = loop.stop_reason
    print(json.dumps(stats, indent=2))
    return 0


def cmd_auto(
    flow_path: Optional[str],
    template: Optional[str],
    onnx_model: Optional[str],
    roi_vals: list[float],
    cycles: int,
    mock: bool,
    serial: Optional[str],
    db_path: str,
    transport: str,
    policy_path: Optional[str] = None,
    no_shell: bool = False,
    goal: Optional[str] = None,
    max_steps: int = 5,
    allow_mock_vlm: bool = False,
    confirm_sensitive: bool = False,
    trace_dir: Optional[str] = None,
) -> int:
    from src.common.coords import NormBox
    from src.common.types import TrackMode
    from src.engine import DT4VEngine
    from src.l0_bus.factory import create_l0_bus
    from src.track_a.policy import load_track_a_policy
    from src.track_b.l1_utg import SQLiteUTG

    utg = SQLiteUTG(db_path)
    policy = load_track_a_policy(policy_path) if policy_path else None
    detector = _build_track_a_detector(template, onnx_model) if (not policy and (template or onnx_model)) else None
    roi = NormBox(*roi_vals)
    cb = _make_confirm_cb(confirm_sensitive)
    tracer = _make_tracer(trace_dir)
    try:
        if mock:
            video, touch, proto = _make_mock_bus()
            eng = DT4VEngine(
                video,
                touch,
                proto,
                utg=utg,
                confirm_callback=cb,
                humanize=False,
                enable_shell=not no_shell,
                allow_mock_vlm=True,
                tracer=tracer,
            )
            eng.track_b.settle.settle_s = 0.0
            mock_force = None
            if (policy is not None or detector is not None) and not (flow_path or goal):
                mock_force = TrackMode.TRACK_A
            elif (flow_path or goal) and policy is None and detector is None:
                mock_force = TrackMode.TRACK_B
            res = eng.run_auto(
                max_cycles=cycles,
                track_a_detector=detector,
                track_a_roi=roi,
                flow_path=flow_path,
                force_track=mock_force,
                track_a_policy=policy,
                goal=goal,
                max_goal_steps=max_steps,
            )
        else:
            video, touch, proto, resolved = create_l0_bus(transport=transport, serial=serial)
            video.start()
            try:
                device_id = _resolve_stable_device_id(proto, video, serial, resolved)
                eng = DT4VEngine(
                    video,
                    touch,
                    proto,
                    utg=utg,
                    confirm_callback=cb,
                    device_id=device_id,
                    enable_shell=not no_shell,
                    app_version_provider=getattr(proto, "get_app_version", None),
                    allow_mock_vlm=allow_mock_vlm,
                    tracer=tracer,
                )
                res = eng.run_auto(
                    max_cycles=cycles,
                    track_a_detector=detector,
                    track_a_roi=roi,
                    flow_path=flow_path,
                    track_a_policy=policy,
                    goal=goal,
                    max_goal_steps=max_steps,
                )
            finally:
                video.stop()
        print(json.dumps(res, indent=2))
        return 0
    finally:
        utg.close()


def cmd_snapshot(out_path: str, serial: Optional[str], transport: str, preview_b64: bool = False) -> int:
    import cv2
    from src.l0_bus.factory import create_l0_bus

    video, _, _, _ = create_l0_bus(transport=transport, serial=serial, max_fps=30)
    video.start()
    try:
        pkt = video.wait_for_frame(after_seq=0, timeout=3.0)
        if pkt is None:
            raise RuntimeError("Timed out waiting for live scrcpy frame.")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cv2.imwrite(out_path, pkt.frame)
        out: dict[str, Any] = {"saved": out_path, "shape": list(pkt.frame.shape), "seq": pkt.seq}
        if preview_b64:
            h, w = pkt.frame.shape[:2]
            scale = min(1.0, 360.0 / float(max(1, w)))
            thumb = cv2.resize(pkt.frame, (max(1, int(w * scale)), max(1, int(h * scale))))
            ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                uri = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
                if len(uri) < 55_000:
                    out["preview_data_uri"] = uri
        print(json.dumps(out))
        return 0
    finally:
        video.stop()


def cmd_shell_status(package: Optional[str], db_path: str) -> int:
    if not os.path.exists(db_path):
        print(
            json.dumps(
                {
                    "db_exists": False,
                    "geo_count": 0,
                    "grid_count": 0,
                    "route_count": 0,
                    "geo_records": [],
                    "grid_records": [],
                    "route_records": [],
                },
                indent=2,
            )
        )
        return 0
    from src.shell.controller import ShellController

    ctrl = ShellController(db_path=db_path)
    try:
        status = ctrl.inspect_status(package=package)
        print(json.dumps(status, indent=2))
        return 0
    finally:
        ctrl.close()


def cmd_shell_calibrate(
    package: str,
    pred: list[float],
    true: list[float],
    grid1000: bool,
    device_id: str,
    tier: str,
    orient: str,
    app_version: str,
    db_path: str,
) -> int:
    lo, hi = (0.0, 1000.0) if grid1000 else (0.0, 1.0)
    coords = [("pred_x", pred[0]), ("pred_y", pred[1]), ("true_x", true[0]), ("true_y", true[1])]
    for name, val in coords:
        if val < lo or val > hi:
            print(f"Error: {name}={val} out of range [{lo}, {hi}]", file=sys.stderr)
            return 2

    px, py = (pred[0] / 1000.0, pred[1] / 1000.0) if grid1000 else (pred[0], pred[1])
    tx, ty = (true[0] / 1000.0, true[1] / 1000.0) if grid1000 else (true[0], true[1])

    from src.common.coords import NormPoint
    from src.shell.controller import ShellController

    ctrl = ShellController(db_path=db_path)
    try:
        updated = ctrl.record_manual_correction(
            pred_pt=NormPoint(px, py),
            true_pt=NormPoint(tx, ty),
            package=package,
            orientation_bucket=orient,
            device_id=device_id,
            tier=tier,
            app_version=app_version,
        )
        print(
            json.dumps(
                {
                    "updated": bool(updated),
                    "package": package,
                    "device_id": device_id,
                    "tier": tier,
                    "orientation_bucket": orient,
                    "pred": [px, py],
                    "true": [tx, ty],
                },
                indent=2,
            )
        )
        return 0
    finally:
        ctrl.close()


def cmd_shell_reset(package: Optional[str], reset_all: bool, db_path: str) -> int:
    if not package and not reset_all:
        print("Error: specify --package PKG or --all", file=sys.stderr)
        return 2
    if not os.path.exists(db_path):
        print(
            json.dumps(
                {
                    "db_exists": False,
                    "geo_calibrations": 0,
                    "geo_samples": 0,
                    "grid_weights": 0,
                    "route_stats": 0,
                },
                indent=2,
            )
        )
        return 0
    from src.shell.controller import ShellController

    ctrl = ShellController(db_path=db_path)
    try:
        deleted = ctrl.reset_memory(package=None if reset_all else package)
        print(json.dumps({"db_exists": True, **deleted}, indent=2))
        return 0
    finally:
        ctrl.close()


def _distinct_report_paths(db_path: str, *outputs: Optional[str]) -> bool:
    """Catch accidental output collisions before opening SQLite or starting exploration."""
    db = os.path.realpath(db_path)
    reserved = [db + suffix for suffix in ("", "-wal", "-shm", "-journal")]
    for output in outputs:
        if output is None:
            continue
        candidate = os.path.realpath(output)
        for path in reserved:
            collides = os.path.normcase(candidate) == os.path.normcase(path)
            if not collides:
                try:
                    collides = os.path.samefile(candidate, path)  # includes hard links
                except FileNotFoundError:
                    pass  # A new output (or an inactive sidecar) need not exist yet.
                except OSError as exc:
                    print(f"Error: cannot verify output path {output!r}: {exc}", file=sys.stderr)
                    return False
            if collides:
                print(f"Error: output path {output!r} conflicts with {path!r}.", file=sys.stderr)
                return False
        reserved.append(candidate)
    return True


def cmd_shell_export(out_path: str, package: Optional[str], db_path: str) -> int:
    if not _distinct_report_paths(db_path, out_path):
        return 2
    if not os.path.exists(db_path):
        print(f"Error: database not found: {db_path}", file=sys.stderr)
        return 2
    from src.shell.controller import ShellController

    ctrl = ShellController(db_path=db_path)
    try:
        snap = ctrl.export_memory(package=package)
    finally:
        ctrl.close()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(snap, f, indent=2, allow_nan=False)
    print(
        json.dumps(
            {
                "out": out_path,
                "geo_calibrations": len(snap["geo_calibrations"]),
                "geo_samples": len(snap["geo_samples"]),
                "grid_weights": len(snap["grid_weights"]),
                "route_stats": len(snap["route_stats"]),
            },
            indent=2,
        )
    )
    return 0


def cmd_shell_import(in_path: str, db_path: str) -> int:
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"Error: cannot read snapshot: {exc}", file=sys.stderr)
        return 2
    from src.shell.controller import ShellController

    ctrl = ShellController(db_path=db_path)
    try:
        try:
            imported = ctrl.import_memory(data)
        except ValueError as exc:
            print(f"Error: invalid snapshot: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"imported": imported}, indent=2))
        return 0
    finally:
        ctrl.close()


def cmd_tree_status(package: Optional[str], db_path: str) -> int:
    if not os.path.exists(db_path):
        print(
            json.dumps(
                {
                    "db_exists": False,
                    "state_count": 0,
                    "edge_count": 0,
                    "active_edges": 0,
                    "demoted_edges": 0,
                    "packages": [],
                },
                indent=2,
            )
        )
        return 0
    from src.track_b.l1_utg import SQLiteUTG

    utg = SQLiteUTG(db_path)
    try:
        summary = utg.get_utg_summary(package=package)
        print(json.dumps({"db_exists": True, **summary}, indent=2))
        return 0
    finally:
        utg.close()


def cmd_tree_export(out_path: str, package: Optional[str], db_path: str) -> int:
    if not _distinct_report_paths(db_path, out_path):
        return 2
    if not os.path.exists(db_path):
        print(f"Error: database not found: {db_path}", file=sys.stderr)
        return 2
    from src.shell.controller import ShellController
    from src.track_b.l1_utg import SQLiteUTG
    from src.track_b.tree_ops import export_base_bundle

    utg = SQLiteUTG(db_path)
    shell = ShellController(conn=utg.conn)
    try:
        bundle = export_base_bundle(utg, shell, package=package)
    finally:
        utg.close()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, allow_nan=False)
    utg_snap = bundle.get("utg", {})
    print(
        json.dumps(
            {
                "out": out_path,
                "states": len(utg_snap.get("states", [])),
                "edges": len(utg_snap.get("edges", [])),
            },
            indent=2,
        )
    )
    return 0


def cmd_tree_merge(in_path: str, db_path: str) -> int:
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            bundle = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"Error: cannot read bundle: {exc}", file=sys.stderr)
        return 2
    from src.shell.controller import ShellController
    from src.track_b.l1_utg import SQLiteUTG
    from src.track_b.tree_ops import merge_base_bundle

    utg = SQLiteUTG(db_path)
    shell = ShellController(conn=utg.conn)
    try:
        try:
            merged = merge_base_bundle(utg, shell, bundle)
        except ValueError as exc:
            print(f"Error: invalid bundle: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"merged": merged}, indent=2))
        return 0
    finally:
        utg.close()


def cmd_tree_summarize(
    db_path: str,
    trace_dir: Optional[str],
    out_md: Optional[str],
    package: Optional[str],
) -> int:
    if not _distinct_report_paths(db_path, out_md):
        return 2
    if not os.path.exists(db_path):
        print(f"Error: database not found: {db_path}", file=sys.stderr)
        return 2
    from src.shell.controller import ShellController
    from src.track_b.l1_utg import SQLiteUTG
    from src.track_b.tree_ops import format_tree_summary_markdown, summarize_base_tree

    trace_jsonl = os.path.join(trace_dir, "trace.jsonl") if trace_dir else None
    utg = SQLiteUTG(db_path)
    shell = ShellController(conn=utg.conn)
    try:
        summary = summarize_base_tree(utg, shell=shell, trace_jsonl_path=trace_jsonl, package=package)
    finally:
        utg.close()
    md = format_tree_summary_markdown(summary)
    if out_md:
        with open(out_md, "w", encoding="utf-8") as f:
            f.write(md)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_tree_distill(
    db_path: str,
    trace_jsonl: Optional[str] = None,
    n_min: int = 2,
    max_nodes: int = 500,
) -> int:
    if not os.path.exists(db_path):
        print(f"Error: database not found: {db_path}", file=sys.stderr)
        return 2
    from src.track_b.distiller import run_offline_distillation
    from src.track_b.l1_utg import SQLiteUTG

    utg = SQLiteUTG(db_path)
    try:
        res = run_offline_distillation(
            utg,
            trace_jsonl_path=trace_jsonl,
            n_min=n_min,
            max_nodes_per_bucket=max_nodes,
        )
    finally:
        utg.close()
    print(json.dumps(res, indent=2))
    return 0


def cmd_tree_skills(
    package: Optional[str],
    db_path: str,
    show_all: bool = False,
) -> int:
    if not os.path.exists(db_path):
        print(json.dumps({"skills": [], "count": 0}, indent=2))
        return 0
    import dataclasses
    from src.track_b.l1_utg import SQLiteUTG
    from src.track_b.skill_cards import SkillCardStore

    utg = SQLiteUTG(db_path)
    try:
        store = SkillCardStore(utg.conn)
        cards = store.list_skill_cards(package=package, only_certified=not show_all)
        data = [dataclasses.asdict(c) for c in cards]
    finally:
        utg.close()
    print(json.dumps({"skills": data, "count": len(data)}, indent=2))
    return 0


def cmd_tree_export_delta(
    out_path: str,
    since_ts: float = 0.0,
    package: Optional[str] = None,
    db_path: str = "dt4v_utg.db",
) -> int:
    if not _distinct_report_paths(db_path, out_path):
        return 2
    if not os.path.exists(db_path):
        print(f"Error: database not found: {db_path}", file=sys.stderr)
        return 2
    from src.shell.controller import ShellController
    from src.track_b.l1_utg import SQLiteUTG
    from src.track_b.tree_ops import export_delta_bundle

    utg = SQLiteUTG(db_path)
    shell = ShellController(conn=utg.conn)
    try:
        bundle = export_delta_bundle(utg, shell, since_ts=since_ts, package=package)
    finally:
        utg.close()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, ensure_ascii=False)
    print(
        json.dumps(
            {
                "exported": out_path,
                "since_ts": since_ts,
                "states": len(bundle.get("utg", {}).get("states", [])),
                "edges": len(bundle.get("utg", {}).get("edges", [])),
                "skill_cards": len(bundle.get("skill_cards", [])),
                "checksum": bundle.get("checksum", ""),
            },
            indent=2,
        )
    )
    return 0


def cmd_tree_apply_delta(in_path: str, db_path: str = "dt4v_utg.db") -> int:
    if not os.path.exists(in_path):
        print(f"Error: delta bundle not found: {in_path}", file=sys.stderr)
        return 2
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            bundle = json.load(f)
    except Exception as exc:
        print(f"Error: failed to read delta bundle: {exc}", file=sys.stderr)
        return 2

    from src.shell.controller import ShellController
    from src.track_b.l1_utg import SQLiteUTG
    from src.track_b.tree_ops import apply_delta_bundle

    utg = SQLiteUTG(db_path)
    shell = ShellController(conn=utg.conn)
    try:
        stats = apply_delta_bundle(utg, shell, bundle)
    except ValueError as exc:
        print(f"Error: invalid delta bundle: {exc}", file=sys.stderr)
        return 2
    finally:
        utg.close()
    print(json.dumps(stats, indent=2))
    return 0


def cmd_explore(
    seeds_path: Optional[str],
    goals: list[str],
    rounds: int,
    max_steps: int,
    db_path: str,
    trace_dir: Optional[str],
    out_bundle: Optional[str],
    out_md: Optional[str],
    mock: bool,
    allow_mock_vlm: bool,
    serial: Optional[str],
    transport: str,
    no_shell: bool,
    strict_l1: bool = False,
) -> int:
    if not _distinct_report_paths(db_path, out_bundle, out_md):
        return 2
    import yaml
    from src.l0_bus.factory import create_l0_bus
    from src.shell.controller import ShellController
    from src.track_b.l1_utg import SQLiteUTG
    from src.track_b.runner import TrackBRunner
    from src.track_b.tree_ops import export_base_bundle, format_tree_summary_markdown, summarize_base_tree

    seed_goals = list(goals)
    seed_flows: list[str] = []
    if seeds_path:
        with open(seeds_path, "r", encoding="utf-8") as f:
            manifest = yaml.safe_load(f) or {}
        seed_goals.extend(str(g) for g in manifest.get("seeds", []) if str(g).strip())
        seed_flows.extend(str(fl) for fl in manifest.get("flows", []) if str(fl).strip())

    utg = SQLiteUTG(db_path)
    tracer = _make_tracer(trace_dir)
    total_steps = 0
    try:
        if mock:
            video, touch, proto = _make_mock_bus()
            runner = TrackBRunner(
                video,
                touch,
                proto,
                utg,
                humanize=False,
                allow_mock_vlm=True,
                enable_shell=not no_shell,
                tracer=tracer,
                strict_l1_gate=strict_l1,
            )
            runner.settle.settle_s = 0.0
            for _ in range(max(1, rounds)):
                for g in seed_goals:
                    total_steps += len(runner.run_goal(g, max_steps=max_steps))
                for fl in seed_flows:
                    total_steps += len(runner.run_flow(fl))
        else:
            video, touch, proto, resolved = create_l0_bus(transport=transport, serial=serial)
            video.start()
            try:
                device_id = _resolve_stable_device_id(proto, video, serial, resolved)
                runner = TrackBRunner(
                    video,
                    touch,
                    proto,
                    utg,
                    humanize=True,
                    allow_mock_vlm=allow_mock_vlm,
                    device_id=device_id,
                    enable_shell=not no_shell,
                    app_version_provider=getattr(proto, "get_app_version", None),
                    tracer=tracer,
                    strict_l1_gate=strict_l1,
                )
                for _ in range(max(1, rounds)):
                    for g in seed_goals:
                        total_steps += len(runner.run_goal(g, max_steps=max_steps))
                    for fl in seed_flows:
                        total_steps += len(runner.run_flow(fl))
            finally:
                video.stop()

        shell = ShellController(conn=utg.conn) if not no_shell else None
        if out_bundle:
            bundle = export_base_bundle(utg, shell)
            with open(out_bundle, "w", encoding="utf-8") as f:
                json.dump(bundle, f, indent=2, allow_nan=False)
        trace_jsonl = os.path.join(trace_dir, "trace.jsonl") if trace_dir else None
        summary = summarize_base_tree(utg, shell=shell, trace_jsonl_path=trace_jsonl)
        if out_md:
            with open(out_md, "w", encoding="utf-8") as f:
                f.write(format_tree_summary_markdown(summary))
        print(
            json.dumps(
                {
                    "rounds": max(1, rounds),
                    "goals": len(seed_goals),
                    "flows": len(seed_flows),
                    "steps_executed": total_steps,
                    "out_bundle": out_bundle,
                    "out_md": out_md,
                    "overview": summary.get("overview", {}),
                },
                indent=2,
            )
        )
        return 0
    finally:
        utg.close()


def main(argv: Optional[list[str]] = None) -> int:
    try:
        return _main(argv)
    except FlowLaunchError as exc:
        print(str(exc), file=sys.stderr)
        return 1


def _main(argv: Optional[list[str]]) -> int:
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
    p_flow.add_argument("--confirm-sensitive", action="store_true", help="Pre-confirm sensitive/red-zone actions")
    p_flow.add_argument("--no-humanize", action="store_true", help="Disable humanize jitter")
    p_flow.add_argument("--no-shell", action="store_true", help="Disable Shell-Main adaptive calibration")
    p_flow.add_argument("--trace-dir", default=None, help="Write step trace (trace.jsonl + thumbnails) to this dir")
    p_flow.add_argument("--strict-l1", action="store_true", help="Enable v3.0 strict L1 reflex gate")

    p_do = sub.add_parser("do", help="Execute a natural language goal on the device")
    p_do.add_argument("goal", help="Natural language instruction")
    p_do.add_argument("--max-steps", type=int, default=5, help="Max steps")
    p_do.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG path")
    p_do.add_argument("--serial", default=None, help="ADB device serial")
    p_do.add_argument("--transport", choices=["auto", "adb", "shizuku"], default="auto", help="L0 transport")
    p_do.add_argument("--mock", action="store_true", help="Run offline with synthetic mock L0 bus")
    p_do.add_argument("--allow-mock-vlm", action="store_true", help="Allow mock VLM fallback on live device")
    p_do.add_argument("--confirm-sensitive", action="store_true", help="Pre-confirm sensitive/red-zone actions")
    p_do.add_argument("--no-humanize", action="store_true", help="Disable humanize jitter")
    p_do.add_argument("--no-shell", action="store_true", help="Disable Shell-Main adaptive calibration")
    p_do.add_argument("--trace-dir", default=None, help="Write step trace (trace.jsonl + thumbnails) to this dir")
    p_do.add_argument("--strict-l1", action="store_true", help="Enable v3.0 strict L1 reflex gate")

    p_ta = sub.add_parser("track-a", help="Run Track A 20-30Hz real-time pixel loop")
    p_ta.add_argument("--policy", default=None, help="Track A declarative YAML policy path")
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
    p_auto.add_argument("--policy", default=None, help="Optional Track A YAML policy")
    p_auto.add_argument("--template", default=None, help="Optional Track A template PNG")
    p_auto.add_argument("--onnx", default=None, help="Optional Track A YOLOv11n ONNX model")
    p_auto.add_argument("--roi", nargs=4, type=float, default=[0.0, 0.0, 1.0, 1.0], help="Track A ROI")
    p_auto.add_argument("--cycles", type=int, default=10, help="Max cycles")
    p_auto.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG path")
    p_auto.add_argument("--serial", default=None, help="ADB device serial")
    p_auto.add_argument("--transport", choices=["auto", "adb", "shizuku"], default="auto", help="L0 transport")
    p_auto.add_argument("--mock", action="store_true", help="Run offline with synthetic mock L0 bus")
    p_auto.add_argument("--no-shell", action="store_true", help="Disable Shell-Main adaptive calibration")
    p_auto.add_argument("--goal", default=None, help="Natural-language goal to run when Track B is selected")
    p_auto.add_argument("--max-steps", type=int, default=5, help="Max goal steps for --goal")
    p_auto.add_argument("--allow-mock-vlm", action="store_true", help="Allow mock VLM fallback on live device")
    p_auto.add_argument("--confirm-sensitive", action="store_true", help="Pre-confirm sensitive/red-zone actions")
    p_auto.add_argument("--trace-dir", default=None, help="Write step trace (trace.jsonl + thumbnails) to this dir")

    p_snap = sub.add_parser("snapshot", help="Capture one live frame via scrcpy (zero screencap)")
    p_snap.add_argument("--out", default="snapshot.png", help="Output PNG path")
    p_snap.add_argument("--serial", default=None, help="ADB device serial")
    p_snap.add_argument("--transport", choices=["auto", "adb", "shizuku"], default="auto", help="L0 transport")
    p_snap.add_argument("--preview-b64", action="store_true", help="Include <55KB JPEG data URI preview")

    p_shell = sub.add_parser("shell", help="Inspect, calibrate, or reset Shell-Main memory")
    shell_sub = p_shell.add_subparsers(dest="shell_cmd", required=True)

    p_sh_status = shell_sub.add_parser("status", help="Inspect Shell-Main calibration status")
    p_sh_status.add_argument("--package", "-p", "--pkg", dest="package", default=None, help="Filter by package name")
    p_sh_status.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG/Shell DB path")

    p_sh_cal = shell_sub.add_parser("calibrate", help="Record a manual geo calibration correction")
    p_sh_cal.add_argument("--package", "-p", "--pkg", dest="package", required=True, help="Target package name")
    p_sh_cal.add_argument("--pred", nargs=2, type=float, required=True, metavar=("X", "Y"), help="Predicted point")
    p_sh_cal.add_argument("--true", nargs=2, type=float, required=True, metavar=("X", "Y"), help="True point")
    p_sh_cal.add_argument("--grid1000", action="store_true", help="Interpret coordinates in [0, 1000]")
    p_sh_cal.add_argument("--device", default="default", help="Stable device ID")
    p_sh_cal.add_argument("--tier", choices=["l15", "l2"], default="l15", help="Layer tier")
    p_sh_cal.add_argument("--orient", default="portrait_0.45", help="Orientation bucket")
    p_sh_cal.add_argument("--app-version", default="", help="App version string")
    p_sh_cal.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG/Shell DB path")

    p_sh_reset = shell_sub.add_parser("reset", help="Reset Shell-Main memory")
    p_sh_reset.add_argument("--package", "-p", "--pkg", dest="package", default=None, help="Package to reset")
    p_sh_reset.add_argument("--all", dest="reset_all", action="store_true", help="Reset all packages")
    p_sh_reset.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG/Shell DB path")

    p_sh_exp = shell_sub.add_parser("export", help="Export Shell-Main memory snapshot to JSON")
    p_sh_exp.add_argument("--out", required=True, help="Output JSON file")
    p_sh_exp.add_argument("--package", "-p", "--pkg", dest="package", default=None, help="Filter by package")
    p_sh_exp.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG/Shell DB path")

    p_sh_imp = shell_sub.add_parser("import", help="Import Shell-Main memory snapshot from JSON")
    p_sh_imp.add_argument("--in", dest="in_path", required=True, help="Input JSON file")
    p_sh_imp.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG/Shell DB path")

    p_tree = sub.add_parser("tree", help="Inspect, export, merge, and summarize Base UTG + Shell trees")
    tree_sub = p_tree.add_subparsers(dest="tree_cmd", required=True)

    p_tr_status = tree_sub.add_parser("status", help="Inspect UTG tree status")
    p_tr_status.add_argument("--package", "-p", "--pkg", dest="package", default=None, help="Filter by package")
    p_tr_status.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG DB path")

    p_tr_exp = tree_sub.add_parser("export", help="Export portable Base UTG + Shell bundle")
    p_tr_exp.add_argument("--out", required=True, help="Output bundle JSON file")
    p_tr_exp.add_argument("--package", "-p", "--pkg", dest="package", default=None, help="Filter by package")
    p_tr_exp.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG DB path")

    p_tr_merge = tree_sub.add_parser("merge", help="Merge a contributor Base bundle into the main tree")
    p_tr_merge.add_argument("--in", dest="in_path", required=True, help="Input bundle JSON file")
    p_tr_merge.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG DB path")

    p_tr_sum = tree_sub.add_parser("summarize", help="Summarize Base UTG + trace + Shell into JSON/Markdown")
    p_tr_sum.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG DB path")
    p_tr_sum.add_argument("--trace-dir", default=None, help="Optional trace directory containing trace.jsonl")
    p_tr_sum.add_argument("--out-md", default=None, help="Optional output Markdown summary path")
    p_tr_sum.add_argument("--package", "-p", "--pkg", dest="package", default=None, help="Filter by package")

    p_tr_dist = tree_sub.add_parser("distill", help="Run offline distillation to induce/certify Skill Cards")
    p_tr_dist.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG DB path")
    p_tr_dist.add_argument("--trace-jsonl", default=None, help="Optional trace.jsonl path")
    p_tr_dist.add_argument("--n-min", type=int, default=2, help="Minimum distinct sessions to induce skill")
    p_tr_dist.add_argument("--max-nodes", type=int, default=500, help="Max nodes per bucket")

    p_tr_skills = tree_sub.add_parser("skills", help="List distilled Skill Cards")
    p_tr_skills.add_argument("--package", "-p", "--pkg", dest="package", default=None, help="Filter by package")
    p_tr_skills.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG DB path")
    p_tr_skills.add_argument("--all", action="store_true", help="Include uncertified/revoked skills")

    p_tr_exp_d = tree_sub.add_parser("export-delta", help="Export checksummed delta UTG + Shell + SkillCard bundle")
    p_tr_exp_d.add_argument("--out", required=True, help="Output delta JSON path")
    p_tr_exp_d.add_argument("--since-ts", type=float, default=0.0, help="Export records updated since Unix timestamp")
    p_tr_exp_d.add_argument("--package", "-p", "--pkg", dest="package", default=None, help="Filter by package")
    p_tr_exp_d.add_argument("--db", default="dt4v_utg.db", help="SQLite UTG DB path")

    p_tr_app_d = tree_sub.add_parser("apply-delta", help="Verify checksum and atomically apply delta bundle")
    p_tr_app_d.add_argument("--in", dest="in_path", required=True, help="Input delta JSON path")
    p_tr_app_d.add_argument("--db", default="dt4v_utg.db", help="Target SQLite UTG DB path")

    p_exp = sub.add_parser("explore", help="Run automated multi-round Base UTG + Shell exploration")
    p_exp.add_argument("--seeds", default=None, help="Path to YAML seed manifest")
    p_exp.add_argument("--goal", action="append", default=[], help="Goal string (repeatable)")
    p_exp.add_argument("--rounds", type=int, default=3, help="Number of exploration rounds")
    p_exp.add_argument("--max-steps", type=int, default=5, help="Max steps per goal")
    p_exp.add_argument("--db", default="dt4v_base.db", help="SQLite Base DB path")
    p_exp.add_argument("--trace-dir", default=None, help="Optional trace directory")
    p_exp.add_argument("--out-bundle", default=None, help="Optional output Base bundle JSON path")
    p_exp.add_argument("--out-md", default=None, help="Optional output Base summary Markdown path")
    p_exp.add_argument("--mock", action="store_true", help="Run offline with synthetic mock L0 bus")
    p_exp.add_argument("--allow-mock-vlm", action="store_true", help="Allow mock VLM fallback on live device")
    p_exp.add_argument("--serial", default=None, help="ADB device serial")
    p_exp.add_argument("--transport", choices=["auto", "adb", "shizuku"], default="auto", help="L0 transport")
    p_exp.add_argument("--no-shell", action="store_true", help="Disable Shell-Main adaptive calibration")
    p_exp.add_argument("--strict-l1", action="store_true", help="Enable v3.0 strict L1 reflex gate")

    args = parser.parse_args(argv)
    if args.cmd == "probe":
        return cmd_probe()
    if args.cmd == "run-flow":
        return cmd_run_flow(
            args.flow,
            args.db,
            args.mock,
            args.serial,
            not args.no_humanize,
            args.transport,
            args.allow_mock_vlm,
            args.confirm_sensitive,
            args.no_shell,
            args.trace_dir,
            args.strict_l1,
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
            args.confirm_sensitive,
            args.no_shell,
            args.trace_dir,
            args.strict_l1,
        )
    if args.cmd == "track-a":
        return cmd_track_a(
            args.template,
            args.onnx,
            args.roi,
            args.hz,
            args.cooldown,
            args.cycles,
            args.mock,
            args.serial,
            args.transport,
            args.policy,
        )
    if args.cmd == "auto":
        return cmd_auto(
            args.flow,
            args.template,
            args.onnx,
            args.roi,
            args.cycles,
            args.mock,
            args.serial,
            args.db,
            args.transport,
            args.policy,
            args.no_shell,
            args.goal,
            args.max_steps,
            args.allow_mock_vlm,
            args.confirm_sensitive,
            args.trace_dir,
        )
    if args.cmd == "snapshot":
        return cmd_snapshot(args.out, args.serial, args.transport, args.preview_b64)
    if args.cmd == "shell":
        if args.shell_cmd == "status":
            return cmd_shell_status(args.package, args.db)
        if args.shell_cmd == "calibrate":
            return cmd_shell_calibrate(
                args.package,
                args.pred,
                args.true,
                args.grid1000,
                args.device,
                args.tier,
                args.orient,
                args.app_version,
                args.db,
            )
        if args.shell_cmd == "reset":
            return cmd_shell_reset(args.package, args.reset_all, args.db)
        if args.shell_cmd == "export":
            return cmd_shell_export(args.out, args.package, args.db)
        if args.shell_cmd == "import":
            return cmd_shell_import(args.in_path, args.db)
    if args.cmd == "tree":
        if args.tree_cmd == "status":
            return cmd_tree_status(args.package, args.db)
        if args.tree_cmd == "export":
            return cmd_tree_export(args.out, args.package, args.db)
        if args.tree_cmd == "merge":
            return cmd_tree_merge(args.in_path, args.db)
        if args.tree_cmd == "summarize":
            return cmd_tree_summarize(args.db, args.trace_dir, args.out_md, args.package)
        if args.tree_cmd == "distill":
            return cmd_tree_distill(args.db, args.trace_jsonl, args.n_min, args.max_nodes)
        if args.tree_cmd == "skills":
            return cmd_tree_skills(args.package, args.db, args.all)
        if args.tree_cmd == "export-delta":
            return cmd_tree_export_delta(args.out, args.since_ts, args.package, args.db)
        if args.tree_cmd == "apply-delta":
            return cmd_tree_apply_delta(args.in_path, args.db)
    if args.cmd == "explore":
        return cmd_explore(
            args.seeds,
            args.goal,
            args.rounds,
            args.max_steps,
            args.db,
            args.trace_dir,
            args.out_bundle,
            args.out_md,
            args.mock,
            args.allow_mock_vlm,
            args.serial,
            args.transport,
            args.no_shell,
            args.strict_l1,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
