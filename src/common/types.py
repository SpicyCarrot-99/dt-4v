"""Shared dataclasses and enums for DT-4V."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    import numpy as np

from .coords import NormBox, NormPoint


class TrackMode(str, Enum):
    TRACK_A = "track_a"
    TRACK_B = "track_b"


class ActionType(str, Enum):
    TAP = "tap"
    SWIPE = "swipe"
    BACK = "back"
    INPUT = "input"
    DONE = "done"
    INTENT = "intent"
    LONG_PRESS = "long_press"
    HOME = "home"
    ENTER = "enter"
    KEYEVENT = "keyevent"
    WAIT = "wait"


@dataclass
class FramePacket:
    """Latest-frame-wins container. Upper layers use normalized coords only."""
    frame: "np.ndarray"
    timestamp: float
    seq: int
    source: str = "scrcpy"


@dataclass(frozen=True)
class ForegroundApp:
    package: str
    activity: str = ""


@dataclass
class ActionSpec:
    action: ActionType
    point: Optional[NormPoint] = None
    end_point: Optional[NormPoint] = None
    text: str = ""
    conf: float = 1.0
    source_layer: str = "unknown"
    reason: str = ""
    roi: Optional[NormBox] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    duration_ms: int = 0
    keycode: int = 0


@dataclass
class ExecutionStepResult:
    success: bool
    action_spec: Optional[ActionSpec] = None
    before_phash: int = 0
    after_phash: int = 0
    latency_ms: float = 0.0
    layer_used: str = ""
    escalated: bool = False
    blocked_reason: str = ""
    shell_overhead_ms: float = 0.0
    # None: no semantic evidence; legacy success remains a progress heuristic.
    foreground_verified: Optional[bool] = None


@dataclass
class EnvProbeReport:
    python_version: str
    adb_path: str
    adb_version: str
    devices: list[str]
    scrcpy_path: str
    scrcpy_version: str
    scrcpy_server_path: str
    scrcpy_protocol_major: int
    onnx_providers: list[str]
    cuda_available: bool
