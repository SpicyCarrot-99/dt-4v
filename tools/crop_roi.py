"""Real-time ROI crop tool: supports --live scrcpy frame or --image file, exports normalized [0.0, 1.0] box."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.common.coords import NormBox, crop_image_by_norm_box
from src.l0_bus.scrcpy_pipe import ScrcpyVideoPipe


def export_roi_from_array(
    img: np.ndarray,
    out_png: str,
    box: Optional[Tuple[float, float, float, float]] = None,
) -> NormBox:
    h, w = img.shape[:2]
    if box is None:
        rect = cv2.selectROI("DT-4V ROI Selector (Enter/Space to confirm, C to cancel)", img, showCrosshair=True)
        cv2.destroyAllWindows()
        rx, ry, rw, rh = [int(v) for v in rect]
        if rw <= 0 or rh <= 0:
            raise RuntimeError("ROI selection cancelled.")
        norm_box = NormBox(rx / float(w), ry / float(h), (rx + rw) / float(w), (ry + rh) / float(h))
    else:
        norm_box = NormBox(*box)

    crop, actual_box = crop_image_by_norm_box(img, norm_box)
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    cv2.imwrite(out_png, crop)
    return actual_box


def export_roi_from_image(
    image_path: str,
    out_png: str,
    box: Optional[Tuple[float, float, float, float]] = None,
) -> NormBox:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    return export_roi_from_array(img, out_png, box=box)


def capture_live_frame(serial: Optional[str] = None) -> np.ndarray:
    pipe = ScrcpyVideoPipe(serial=serial, max_fps=30)
    pipe.start()
    try:
        pkt = pipe.wait_for_frame(after_seq=0, timeout=3.0)
        if pkt is None:
            raise RuntimeError("Timed out waiting for live scrcpy frame.")
        return pkt.frame
    finally:
        pipe.stop()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DT-4V Normalized ROI Crop Tool")
    parser.add_argument("--image", default=None, help="Input screenshot path")
    parser.add_argument("--live", action="store_true", help="Capture live frame via scrcpy")
    parser.add_argument("--serial", default=None, help="ADB device serial (with --live)")
    parser.add_argument("--out", default="roi_template.png", help="Output cropped template PNG")
    parser.add_argument("--box", nargs=4, type=float, default=None, help="Optional normalized x1 y1 x2 y2")
    args = parser.parse_args(argv)

    box_tuple = tuple(args.box) if args.box else None
    if args.live:
        img = capture_live_frame(serial=args.serial)
        actual = export_roi_from_array(img, args.out, box=box_tuple)
    elif args.image:
        actual = export_roi_from_image(args.image, args.out, box=box_tuple)
    else:
        parser.error("Provide either --live or --image <path>")
        return 2

    roi_list = [round(actual.x1, 4), round(actual.y1, 4), round(actual.x2, 4), round(actual.y2, 4)]
    print(json.dumps({"roi": roi_list, "yaml_snippet": f"roi: {roi_list}", "template": args.out}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
