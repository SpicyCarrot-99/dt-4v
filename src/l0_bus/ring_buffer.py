"""Thread-safe Latest-Frame-Wins single-slot RingBuffer."""
from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import numpy as np

from src.common.types import FramePacket


class LatestFrameRingBuffer:
    """Single-slot overwrite buffer: only the latest frame is retained (zero backlog)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: Optional[FramePacket] = None
        self._seq: int = 0
        self._push_count: int = 0
        self._dropped_count: int = 0
        self._unread: bool = False

    def push(self, frame: "np.ndarray", timestamp: Optional[float] = None, source: str = "scrcpy") -> int:
        ts = time.perf_counter() if timestamp is None else float(timestamp)
        with self._cond:
            self._seq += 1
            self._push_count += 1
            if self._unread:
                self._dropped_count += 1
            self._latest = FramePacket(frame=frame, timestamp=ts, seq=self._seq, source=source)
            self._unread = True
            self._cond.notify_all()
            return self._seq

    def get_latest(self) -> Optional[FramePacket]:
        with self._cond:
            self._unread = False
            return self._latest

    def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]:
        deadline = time.perf_counter() + max(0.0, timeout)
        with self._cond:
            while self._latest is None or self._latest.seq <= after_seq:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)
            self._unread = False
            return self._latest

    @property
    def seq(self) -> int:
        with self._cond:
            return self._seq

    @property
    def push_count(self) -> int:
        with self._cond:
            return self._push_count

    @property
    def dropped_count(self) -> int:
        with self._cond:
            return self._dropped_count
