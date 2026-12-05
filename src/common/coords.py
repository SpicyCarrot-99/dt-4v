"""Normalized coordinate primitives and exact 1/2 zoom backprojection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple

if TYPE_CHECKING:
    import numpy as np


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else float(v))


@dataclass(frozen=True)
class NormPoint:
    """Normalized 2D point in [0.0, 1.0]."""
    x: float
    y: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _clamp01(self.x))
        object.__setattr__(self, "y", _clamp01(self.y))

    def to_grid1000(self) -> Tuple[int, int]:
        return (int(round(self.x * 1000.0)), int(round(self.y * 1000.0)))

    def to_pixel(self, width: int, height: int) -> Tuple[int, int]:
        """Boundary-only conversion to physical pixel coordinates."""
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid screen dimensions: {width}x{height}")
        px = min(width - 1, max(0, int(round(self.x * (width - 1)))))
        py = min(height - 1, max(0, int(round(self.y * (height - 1)))))
        return px, py

    @classmethod
    def from_pixel(cls, px: float, py: float, width: int, height: int) -> "NormPoint":
        if width <= 1 or height <= 1:
            return cls(0.0, 0.0)
        return cls(px / float(width - 1), py / float(height - 1))


@dataclass(frozen=True)
class NormBox:
    """Normalized bounding box [x1, y1, x2, y2] in [0.0, 1.0]."""
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        x1, x2 = _clamp01(self.x1), _clamp01(self.x2)
        y1, y2 = _clamp01(self.y1), _clamp01(self.y2)
        if x2 <= x1:
            x2 = min(1.0, x1 + 1e-4)
        if y2 <= y1:
            y2 = min(1.0, y1 + 1e-4)
        object.__setattr__(self, "x1", x1)
        object.__setattr__(self, "y1", y1)
        object.__setattr__(self, "x2", x2)
        object.__setattr__(self, "y2", y2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> NormPoint:
        return NormPoint((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    def to_pixel_rect(self, width: int, height: int) -> Tuple[int, int, int, int]:
        """Convert normalized box to integer slice indices [px1, py1, px2, py2)."""
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions: {width}x{height}")
        px1 = max(0, min(width - 1, int(round(self.x1 * width))))
        py1 = max(0, min(height - 1, int(round(self.y1 * height))))
        px2 = max(px1 + 1, min(width, int(round(self.x2 * width))))
        py2 = max(py1 + 1, min(height, int(round(self.y2 * height))))
        return px1, py1, px2, py2


def grid1000_to_norm(xy: Tuple[float, float]) -> NormPoint:
    return NormPoint(float(xy[0]) / 1000.0, float(xy[1]) / 1000.0)


def norm_to_grid1000(pt: NormPoint) -> Tuple[int, int]:
    return pt.to_grid1000()


def compute_half_zoom_box(center: NormPoint) -> NormBox:
    """Compute a 0.5 x 0.5 normalized crop box centered around candidate point, clamped to [0, 1]."""
    half_w, half_h = 0.25, 0.25
    x1 = center.x - half_w
    y1 = center.y - half_h
    if x1 < 0.0:
        x1 = 0.0
    elif x1 + 0.5 > 1.0:
        x1 = 0.5
    if y1 < 0.0:
        y1 = 0.0
    elif y1 + 0.5 > 1.0:
        y1 = 0.5
    return NormBox(x1, y1, x1 + 0.5, y1 + 0.5)


def crop_image_by_norm_box(image: "np.ndarray", box: NormBox) -> Tuple["np.ndarray", NormBox]:
    """Crop image by NormBox and return (cropped_view, exact_actual_norm_box).

    Using exact integer slice boundaries for actual_norm_box guarantees < 1px
    backprojection error across arbitrary resolutions.
    """
    h, w = image.shape[:2]
    px1, py1, px2, py2 = box.to_pixel_rect(w, h)
    cropped = image[py1:py2, px1:px2]
    actual_box = NormBox(px1 / float(w), py1 / float(h), px2 / float(w), py2 / float(h))
    return cropped, actual_box


def backproject_local_to_global(local_pt: NormPoint, actual_crop_box: NormBox) -> NormPoint:
    """Map a normalized point inside actual_crop_box back to global [0.0, 1.0]."""
    gx = actual_crop_box.x1 + local_pt.x * actual_crop_box.width
    gy = actual_crop_box.y1 + local_pt.y * actual_crop_box.height
    return NormPoint(gx, gy)
