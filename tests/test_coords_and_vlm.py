import numpy as np

from src.common.coords import (
    NormPoint,
    backproject_local_to_global,
    compute_half_zoom_box,
    crop_image_by_norm_box,
)
from src.track_b.vlm_escalator import MockVLMBackend, VLMEscalator, parse_compact_vlm_json, parse_vlm_action_details


def test_half_zoom_backprojection_error_under_1px() -> None:
    resolutions = [(1080, 2400), (1080, 1920), (1440, 3200)]
    candidates = [
        NormPoint(0.123, 0.234),
        NormPoint(0.501, 0.502),
        NormPoint(0.950, 0.960),
        NormPoint(0.020, 0.030),
    ]
    for w, h in resolutions:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        for gt_pt in candidates:
            gt_px, gt_py = gt_pt.to_pixel(w, h)
            zoom_box = compute_half_zoom_box(gt_pt)
            crop, actual_box = crop_image_by_norm_box(img, zoom_box)
            ch, cw = crop.shape[:2]
            px1, py1, _, _ = actual_box.to_pixel_rect(w, h)
            local_px = gt_px - px1
            local_py = gt_py - py1
            local_pt = NormPoint.from_pixel(local_px, local_py, cw, ch)
            proj = backproject_local_to_global(local_pt, actual_box)
            proj_px, proj_py = proj.to_pixel(w, h)
            err = max(abs(proj_px - gt_px), abs(proj_py - gt_py))
            assert err < 1.0, f"Resolution {w}x{h} err={err}px"


def test_vlm_compact_json_no_cot_and_no_image_stacking() -> None:
    act, pt, conf = parse_compact_vlm_json('{"action":"tap","xy":[250,750],"conf":0.88}')
    assert act.value == "tap"
    assert abs(pt.x - 0.25) < 1e-4
    assert abs(pt.y - 0.75) < 1e-4
    assert conf == 0.88

    # Mock low confidence -> triggers 1/2 zoom-in, and verify no image stacking across turns
    calls = []

    def handler(prompt: str, img: np.ndarray, is_zoom: bool) -> str:
        calls.append((is_zoom, img.shape))
        if not is_zoom:
            return '{"action":"tap","xy":[300,400],"conf":0.55}'
        return '{"action":"tap","xy":[500,500],"conf":0.92}'

    mock_backend = MockVLMBackend(handler=handler)
    vlm = VLMEscalator(l15_backend=mock_backend, l2_backend=mock_backend)
    frame = np.zeros((800, 400, 3), dtype=np.uint8)

    spec1 = vlm.ground("Tap settings", frame, tier="l15")
    assert spec1.meta["zoom_refined"] is True
    assert spec1.conf == 0.92
    assert len(calls) == 2

    # Second turn: verify messages contain only 1 image_url (current frame only)
    vlm.ground("Tap wifi", frame, tier="l15")
    last_msgs = mock_backend.calls[-1]["messages"]
    image_count = sum(
        1
        for m in last_msgs
        if isinstance(m.get("content"), list)
        for item in m["content"]
        if item.get("type") == "image_url"
    )
    assert image_count == 1


def test_vlm_swipe_xy2_and_input_text_parsing() -> None:
    swipe_det = parse_vlm_action_details('<think>reasoning</think>```json\n{"action":"swipe","xy":[500,800],"xy2":[500,200],"conf":0.9}\n```')
    assert swipe_det["action"].value == "swipe"
    assert swipe_det["end_point"] is not None
    assert abs(swipe_det["end_point"].y - 0.2) < 1e-4

    inp_det = parse_vlm_action_details('{"action":"input","xy":[500,500],"text":"hello","conf":0.95}')
    assert inp_det["action"].value == "input"
    assert inp_det["text"] == "hello"

    # Zoom refinement can switch action to DONE
    def zoom_done_handler(prompt: str, img: np.ndarray, is_zoom: bool) -> str:
        if not is_zoom:
            return '{"action":"tap","xy":[500,500],"conf":0.4}'
        return '{"action":"done","xy":[500,500],"conf":0.99}'

    vlm = VLMEscalator(l15_backend=MockVLMBackend(handler=zoom_done_handler))
    spec = vlm.ground("Finish", np.zeros((400, 200, 3), dtype=np.uint8), tier="l15")
    assert spec.action.value == "done"
    vlm.record_outcome("changed=True")
    assert "changed=True" in vlm.history_summaries[-1]
