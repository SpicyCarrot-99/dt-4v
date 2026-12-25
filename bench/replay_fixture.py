"""Deterministic menu fixture. No device, network or model is used."""
from __future__ import annotations

import numpy as np


TASKS = (
    ("open_wifi", "Tap Wi-Fi"), ("open_display", "Tap Display"),
    ("open_battery", "Tap Battery"), ("open_sound", "Tap Sound"),
    ("open_storage", "Tap Storage"), ("open_security", "Tap Security"),
)
# Per-button icon colours. Grounding reads their pixels, not the hit rectangles.
_ICONS = ((52, 111, 228), (210, 70, 180), (110, 175, 45),
          (200, 155, 60), (60, 149, 188), (163, 70, 130))
# Distinct destination title bars; menu icons use a different palette.
_TITLES = ((45, 65, 112), (83, 55, 123), (70, 119, 55),
           (121, 81, 51), (112, 55, 76), (65, 119, 119))


def _detail(size, viewport, index):
    h, w = size
    x, y, r, b = viewport
    out = np.zeros((h, w, 3), dtype=np.uint8)
    cut = y + (b - y) // 3
    out[y:cut, x:r] = _TITLES[index]
    out[cut:b, x:r] = 244
    # Synthetic content rows distinguish detail pages from the menu and a blank page.
    for row in range(3):
        start = cut + (b - cut) * (1 + 2 * row) // 8
        out[start:start + max(1, (b-y)//30), x+(r-x)//8:r-(r-x)//5] = 95
    return out


def visible_goal(frame, key, viewport):
    """Independent screen oracle: no touch history, runner flag or internal page ID."""
    index = next(i for i, (name, _) in enumerate(TASKS) if name == key)
    # Exact comparison is intentional for synthetic, uncompressed fixtures, not a device matcher.
    return np.array_equal(frame, _detail(frame.shape[:2], viewport, index))


def locate(prompt, frame):
    """Scripted mock grounding: find the requested icon in the actual screenshot."""
    _, prompt = prompt.split("Goal: ", 1)
    label = prompt.split(".", 1)[0]
    index = next(i for i, (_, name) in enumerate(TASKS) if name == label)
    ys, xs = np.where(np.all(frame == _ICONS[index], axis=2))
    if not len(xs):
        raise ValueError("requested icon is not visible")
    h, w = frame.shape[:2]
    return [round(1000 * float(xs.mean()) / (w-1)), round(1000 * float(ys.mean()) / (h-1))]


class ReplayScene:
    def __init__(self, width=200, height=400, viewport=None):
        self.width, self.height = width, height
        self.viewport = viewport or (0, 0, width, height)
        x, y, r, b = self.viewport
        if not (0 <= x < r <= width and 0 <= y < b <= height and r-x >= 60 and b-y >= 60):
            raise ValueError("invalid replay viewport")
        self.buttons = []
        for i in range(len(TASKS)):
            col, row = i % 2, i // 2
            self.buttons.append((
                x + (r-x)*(5+48*col)//100, y + (b-y)*(12+28*row)//100,
                x + (r-x)*(47+48*col)//100, y + (b-y)*(32+28*row)//100,
            ))
        self.reset()

    def reset(self):
        self.menu = True
        self.frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        x, y, r, b = self.viewport
        self.frame[y:b, x:r] = 232
        for icon, (l, t, r, b) in zip(_ICONS, self.buttons):
            self.frame[t:b, l:r] = icon

    def tap(self, px, py):
        if self.menu:
            for i, (l, t, r, b) in enumerate(self.buttons):
                if l <= px < r and t <= py < b:
                    self.menu = False
                    self.frame = _detail((self.height, self.width), self.viewport, i)
                    break
