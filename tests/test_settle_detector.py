import numpy as np

from src.track_b.settle_detector import SettleDetector


def test_settle_detector_masks_dynamic_carousel_and_does_not_deadlock() -> None:
    det = SettleDetector(rows=12, cols=8, sim_threshold=0.97, settle_ms=100.0)
    base = np.full((240, 160, 3), 200, dtype=np.uint8)

    t = 0.0
    settled_res = None
    for i in range(20):
        frame = base.copy()
        # Top 20% rows continuously flicker (enough to keep raw sim < 0.97 until masked)
        val = (i * 97) % 255
        frame[0:48, :] = val
        res = det.feed(frame, timestamp=t)
        t += 0.030  # 30ms per frame
        if res.settled:
            settled_res = res
            break

    assert settled_res is not None, "SettleDetector deadlocked on dynamic flickering region"
    assert settled_res.dynamic_block_ratio > 0.0
    assert settled_res.static_similarity >= 0.97
