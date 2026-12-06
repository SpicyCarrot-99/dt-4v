"""scrcpy v2/v3 Control Socket Touch & Key Injector (direct binary socket, no shell)."""
from __future__ import annotations

import random
import socket
import struct
import threading
from typing import Callable, Optional, Tuple

from src.common.coords import NormPoint
from src.l0_bus.interfaces import TouchBus

# scrcpy control message types (v2/v3)
MSG_TYPE_INJECT_KEYCODE = 0
MSG_TYPE_INJECT_TEXT = 1
MSG_TYPE_INJECT_TOUCH_EVENT = 2
MSG_TYPE_BACK_OR_SCREEN_ON = 4
MSG_TYPE_SET_CLIPBOARD = 9

ACTION_DOWN = 0
ACTION_UP = 1
ACTION_MOVE = 2

POINTER_ID_GENERIC_FINGER = -2
AMOTION_EVENT_BUTTON_PRIMARY = 1


def pack_touch_event(
    action: int,
    x: int,
    y: int,
    screen_w: int,
    screen_h: int,
    pointer_id: int = POINTER_ID_GENERIC_FINGER,
    pressure: float = 1.0,
    action_button: int = AMOTION_EVENT_BUTTON_PRIMARY,
    buttons: int = AMOTION_EVENT_BUTTON_PRIMARY,
) -> bytes:
    """Serialize scrcpy v2/v3 INJECT_TOUCH_EVENT (exact 32 bytes, big-endian)."""
    pressure_u16 = 0xFFFF if pressure >= 1.0 else max(0, min(0xFFFF, int(round(pressure * 0xFFFF))))
    return struct.pack(
        ">BBqiiHHHII",
        MSG_TYPE_INJECT_TOUCH_EVENT,
        action & 0xFF,
        pointer_id,
        int(x),
        int(y),
        int(screen_w) & 0xFFFF,
        int(screen_h) & 0xFFFF,
        pressure_u16,
        int(action_button),
        int(buttons),
    )


def pack_keycode_event(action: int, keycode: int, repeat: int = 0, metastate: int = 0) -> bytes:
    return struct.pack(">BBIII", MSG_TYPE_INJECT_KEYCODE, action & 0xFF, int(keycode), int(repeat), int(metastate))


def pack_text_event(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack(">BI", MSG_TYPE_INJECT_TEXT, len(data)) + data


def pack_set_clipboard_event(text: str, paste: bool = True, sequence: int = 0) -> bytes:
    data = text.encode("utf-8")
    return struct.pack(">BQBI", MSG_TYPE_SET_CLIPBOARD, int(sequence), 1 if paste else 0, len(data)) + data


def pack_back_or_screen_on(action: int = ACTION_DOWN) -> bytes:
    return struct.pack(">BB", MSG_TYPE_BACK_OR_SCREEN_ON, action & 0xFF)


class ScrcpyTouchInjector(TouchBus):
    """Low-latency touch injector over scrcpy control socket."""

    def __init__(
        self,
        sock_provider: Callable[[], Optional[socket.socket]],
        resolution_provider: Callable[[], Tuple[int, int]],
        wait_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self._sock_provider = sock_provider
        self._resolution_provider = resolution_provider
        self._stop_event = threading.Event()
        self._wait_fn = wait_fn if wait_fn is not None else self._stop_event.wait
        self._send_lock = threading.Lock()

    def _send(self, payload: bytes) -> None:
        sock = self._sock_provider()
        if sock is None:
            raise RuntimeError("scrcpy control socket is not connected.")
        with self._send_lock:
            sock.sendall(payload)

    def _to_pixel(self, pt: NormPoint, humanize: bool) -> Tuple[int, int, int, int]:
        w, h = self._resolution_provider()
        if w <= 0 or h <= 0:
            w, h = 1080, 2400
        px, py = pt.to_pixel(w, h)
        if humanize:
            px = min(w - 1, max(0, px + random.randint(-3, 3)))
            py = min(h - 1, max(0, py + random.randint(-3, 3)))
        return px, py, w, h

    def tap(self, pt: NormPoint, humanize: bool = False) -> None:
        px, py, w, h = self._to_pixel(pt, humanize=humanize)
        down_pkt = pack_touch_event(ACTION_DOWN, px, py, w, h, pressure=1.0, action_button=0, buttons=0)
        up_pkt = pack_touch_event(ACTION_UP, px, py, w, h, pressure=0.0, action_button=0, buttons=0)
        self._send(down_pkt)
        if humanize:
            self._wait_fn(random.uniform(0.030, 0.060))
        self._send(up_pkt)

    def swipe(
        self,
        start: NormPoint,
        end: NormPoint,
        duration_ms: int = 250,
        steps: int = 10,
        humanize: bool = False,
    ) -> None:
        sx, sy, w, h = self._to_pixel(start, humanize=humanize)
        ex, ey, _, _ = self._to_pixel(end, humanize=humanize)
        steps = max(2, steps)
        step_dt = max(0.005, (duration_ms / 1000.0) / steps)

        self._send(pack_touch_event(ACTION_DOWN, sx, sy, w, h, pressure=1.0, action_button=0, buttons=0))
        for i in range(1, steps + 1):
            t = i / float(steps)
            ix = int(round(sx + (ex - sx) * t))
            iy = int(round(sy + (ey - sy) * t))
            self._wait_fn(step_dt)
            self._send(pack_touch_event(ACTION_MOVE, ix, iy, w, h, pressure=1.0, action_button=0, buttons=0))
        self._send(pack_touch_event(ACTION_UP, ex, ey, w, h, pressure=0.0, action_button=0, buttons=0))

    def long_press(self, pt: NormPoint, duration_ms: int = 600, humanize: bool = False) -> None:
        px, py, w, h = self._to_pixel(pt, humanize=humanize)
        dur = max(100, min(10000, int(duration_ms)))
        if humanize:
            dur = max(100, min(10000, dur + random.randint(-25, 25)))
        self._send(pack_touch_event(ACTION_DOWN, px, py, w, h, pressure=1.0, action_button=0, buttons=0))
        self._wait_fn(dur / 1000.0)
        self._send(pack_touch_event(ACTION_UP, px, py, w, h, pressure=0.0, action_button=0, buttons=0))

    def press_key(self, keycode: int) -> None:
        code = int(keycode)
        if code < 0:
            raise ValueError(f"keycode must be >= 0, got {keycode}")
        self._send(pack_keycode_event(ACTION_DOWN, code))
        self._send(pack_keycode_event(ACTION_UP, code))

    def press_back(self) -> None:
        self._send(pack_back_or_screen_on(ACTION_DOWN))
        self._send(pack_back_or_screen_on(ACTION_UP))

    def inject_text(self, text: str) -> None:
        if not text:
            return
        if all(ord(ch) < 128 for ch in text):
            self._send(pack_text_event(text))
        else:
            # scrcpy INJECT_TEXT is ASCII-only; non-ASCII/Chinese uses SET_CLIPBOARD + paste
            self._send(pack_set_clipboard_event(text, paste=True))
