"""DT-4V Unified Dual-Track Engine: L0 + Arbitrator + Track A + Track B + Guardrails."""
from __future__ import annotations

import sys
from typing import Any, Dict, Optional

from src.arbitrator import TrackArbitrator
from src.common.coords import NormBox
from src.common.types import TrackMode
from src.guardrails.safety import SafetyGuard
from src.l0_bus.interfaces import ProtocolBus, TouchBus, VideoSource
from src.track_a.realtime_loop import PixelDetector, RealtimePixelLoop
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.runner import TrackBRunner


def cli_confirm_callback(reason: str) -> bool:
    """Interactive terminal confirmation for red-zone / sensitive actions."""
    if not sys.stdin or not sys.stdin.isatty():
        return False
    try:
        ans = input(f"\n[DT-4V SAFETY] {reason}\nAllow this action? [y/N]: ").strip().lower()
        return ans in ("y", "yes")
    except EOFError:
        return False


class DT4VEngine:
    """Unified coordinator wiring L0 Bus, Arbitrator, Track A, Track B, and Guardrails."""

    def __init__(
        self,
        video_source: VideoSource,
        touch_bus: TouchBus,
        protocol_bus: ProtocolBus,
        utg: Optional[SQLiteUTG] = None,
        arbitrator: Optional[TrackArbitrator] = None,
        safety_guard: Optional[SafetyGuard] = None,
        confirm_callback: Optional[Any] = cli_confirm_callback,
        humanize: bool = True,
    ) -> None:
        self.video = video_source
        self.touch = touch_bus
        self.proto = protocol_bus
        self.utg = utg or SQLiteUTG("dt4v_utg.db")
        self.arbitrator = arbitrator or TrackArbitrator()
        self.safety = safety_guard or SafetyGuard()
        self.track_b = TrackBRunner(
            video_source=self.video,
            touch_bus=self.touch,
            protocol_bus=self.proto,
            utg=self.utg,
            safety_guard=self.safety,
            confirm_callback=confirm_callback,
            humanize=humanize,
        )

    def run_auto(
        self,
        max_cycles: int = 10,
        track_a_detector: Optional[PixelDetector] = None,
        track_a_roi: NormBox = NormBox(0.0, 0.0, 1.0, 1.0),
        flow_path: Optional[str] = None,
        force_track: Optional[TrackMode] = None,
    ) -> Dict[str, Any]:
        track_a_loop = (
            RealtimePixelLoop(
                self.video,
                self.touch,
                track_a_detector,
                roi=track_a_roi,
                safety_guard=self.safety,
            )
            if track_a_detector is not None
            else None
        )
        modes_seen = []
        flow_ran = False
        for _ in range(max_cycles):
            pkt = self.video.wait_for_frame(after_seq=0, timeout=0.5)
            frame = pkt.frame if pkt is not None else None
            fg = self.proto.get_foreground_app()
            mode = self.arbitrator.decide(fg, frame=frame, force_track=force_track)
            modes_seen.append(mode.value)

            if mode == TrackMode.TRACK_A and track_a_loop is not None:
                track_a_loop.step_once(frame)
            elif mode == TrackMode.TRACK_B and flow_path and not flow_ran:
                self.track_b.run_flow(flow_path)
                flow_ran = True
                break

        return {
            "cycles": len(modes_seen),
            "modes": modes_seen,
            "track_a_stats": track_a_loop.stats() if track_a_loop is not None else None,
            "flow_ran": flow_ran,
        }
