"""OpenAI-compatible L1.5/L2 VLM Escalator with zero-CoT JSON, 1/2 zoom-in, and Mock fallback."""
from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.common.coords import (
    NormPoint,
    backproject_local_to_global,
    compute_half_zoom_box,
    crop_image_by_norm_box,
    grid1000_to_norm,
)
from src.common.env import is_vlm_env_configured
from src.common.types import ActionSpec, ActionType


SYSTEM_PROMPT_NO_COT = (
    "You are a precise Android GUI grounding engine. "
    "DO NOT output chain-of-thought, reasoning, or markdown. "
    "Output ONLY one compact JSON object matching: "
    '{"action":"tap|long_press|swipe|back|home|enter|input|wait|done","xy":[0..1000,0..1000],"conf":0.0..1.0} '
    '(optional "xy2":[0..1000,0..1000] for swipe, optional "text":"..." for input, '
    'optional "duration_ms":600 for long_press/wait/swipe, optional "hint_applicable":true|false)'
)


@dataclass
class VLMResponse:
    action: ActionType
    point: NormPoint
    conf: float
    raw_text: str = ""
    zoom_refined: bool = False
    tier: str = "mock"


def encode_png_base64(image_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("Failed to encode lossless PNG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def parse_vlm_action_details(text: str) -> Dict[str, Any]:
    raw = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL | re.IGNORECASE).strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in VLM output: {raw[:120]}")
    data = json.loads(m.group(0))
    act_str = str(data.get("action", "tap")).lower().strip()
    act_map = {
        "tap": ActionType.TAP,
        "swipe": ActionType.SWIPE,
        "back": ActionType.BACK,
        "input": ActionType.INPUT,
        "done": ActionType.DONE,
        "long_press": ActionType.LONG_PRESS,
        "home": ActionType.HOME,
        "enter": ActionType.ENTER,
        "keyevent": ActionType.KEYEVENT,
        "wait": ActionType.WAIT,
    }
    if act_str not in act_map:
        raise ValueError(f"Unsupported action: {act_str}")
    xy = data.get("xy", [500, 500])
    if not isinstance(xy, (list, tuple)) or len(xy) < 2:
        raise ValueError(f"Invalid xy field: {xy}")
    pt = grid1000_to_norm((float(xy[0]), float(xy[1])))
    conf = max(0.0, min(1.0, float(data.get("conf", 0.5))))
    xy2 = data.get("xy2")
    end_pt = grid1000_to_norm((float(xy2[0]), float(xy2[1]))) if isinstance(xy2, (list, tuple)) and len(xy2) >= 2 else None
    input_text = str(data.get("text", ""))
    action = act_map[act_str]
    default_dur = {ActionType.LONG_PRESS: 600, ActionType.WAIT: 1000, ActionType.SWIPE: 250}.get(action, 0)
    try:
        duration_ms = int(float(data.get("duration_ms", default_dur)))
    except (TypeError, ValueError):
        duration_ms = default_dur
    duration_ms = max(0, min(10000, duration_ms))
    try:
        keycode = max(0, int(data.get("keycode", 0)))
    except (TypeError, ValueError):
        keycode = 0
    raw_ha = data.get("hint_applicable", None)
    hint_applicable: Optional[bool] = None if raw_ha is None else bool(raw_ha)
    return {
        "action": action,
        "point": pt,
        "end_point": end_pt,
        "text": input_text,
        "conf": conf,
        "duration_ms": duration_ms,
        "keycode": keycode,
        "hint_applicable": hint_applicable,
    }


def parse_compact_vlm_json(text: str) -> Tuple[ActionType, NormPoint, float]:
    details = parse_vlm_action_details(text)
    return details["action"], details["point"], details["conf"]


class MockVLMBackend:
    """Deterministic/scriptable mock VLM backend when API env vars are not configured."""

    def __init__(self, handler: Optional[Callable[[str, np.ndarray, bool], str]] = None) -> None:
        self.handler = handler
        self.calls: List[Dict[str, Any]] = []

    def complete(self, messages: List[Dict[str, Any]], image_bgr: np.ndarray, is_zoom: bool) -> str:
        self.calls.append({"messages": messages, "shape": image_bgr.shape, "is_zoom": is_zoom})
        if self.handler is not None:
            prompt_text = str(messages[-1].get("content", ""))
            return self.handler(prompt_text, image_bgr, is_zoom)
        if is_zoom:
            return '{"action":"tap","xy":[500,500],"conf":0.95}'
        return '{"action":"tap","xy":[500,500],"conf":0.85}'


class OpenAICompatBackend:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 20.0) -> None:
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY", timeout=timeout)
        self.model = model

    def complete(self, messages: List[Dict[str, Any]], image_bgr: np.ndarray, is_zoom: bool) -> str:
        del image_bgr, is_zoom  # Already embedded in messages[ -1 ]
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.0,
            max_tokens=256,
        )
        return resp.choices[0].message.content or ""


class VLMEscalator:
    """L1.5 (local) -> L2 (cloud) VLM grounding with 1/2 zoom-in & zero image stacking."""

    def __init__(
        self,
        l15_backend: Optional[Any] = None,
        l2_backend: Optional[Any] = None,
        zoom_conf_threshold: float = 0.75,
    ) -> None:
        self.zoom_conf_threshold = zoom_conf_threshold
        self.history_summaries: List[str] = []

        self.l15_backend = l15_backend or self._build_env_backend("DT4V_L15")
        self.l2_backend = l2_backend or self._build_env_backend("DT4V_L2")

    @property
    def is_l15_configured(self) -> bool:
        return not isinstance(self.l15_backend, MockVLMBackend)

    @property
    def is_l2_configured(self) -> bool:
        return not isinstance(self.l2_backend, MockVLMBackend)

    @staticmethod
    def _build_env_backend(prefix: str) -> Any:
        if not is_vlm_env_configured(prefix):
            return MockVLMBackend()
        base_url = os.environ.get(f"{prefix}_BASE_URL", "").strip()
        api_key = os.environ.get(f"{prefix}_API_KEY", "").strip()
        model = os.environ.get(f"{prefix}_MODEL", "").strip()
        return OpenAICompatBackend(base_url=base_url, api_key=api_key, model=model)

    def sparse_context_reset(self, tam_summary: str, failed_blacklist: Sequence[str]) -> None:
        self.history_summaries.clear()
        if tam_summary:
            self.history_summaries.append(f"[TAM] {tam_summary}")
        if failed_blacklist:
            self.history_summaries.append("[Blacklist] " + "; ".join(str(x) for x in failed_blacklist[-6:]))

    def build_messages(
        self,
        task_prompt: str,
        image_bgr: np.ndarray,
        blacklisted_points: Optional[List[NormPoint]] = None,
        is_zoom: bool = False,
        soft_prior_text: str = "",
    ) -> List[Dict[str, Any]]:
        """Build messages with text-only history + single lossless current frame (no image stacking)."""
        msgs: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT_NO_COT}]
        if self.history_summaries:
            hist_text = "Recent actions (text only):\n" + "\n".join(self.history_summaries[-5:])
            msgs.append({"role": "user", "content": hist_text})

        bl_note = ""
        if blacklisted_points:
            coords = [pt.to_grid1000() for pt in blacklisted_points]
            bl_note = f" Avoid blacklisted [0..1000] points: {coords}."

        zoom_note = " [1/2 ZOOMED CROP: locate exact center inside this crop]" if is_zoom else ""
        prior_note = f" {soft_prior_text}" if soft_prior_text else ""
        b64 = encode_png_base64(image_bgr)
        msgs.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Goal: {task_prompt}.{bl_note}{prior_note}{zoom_note}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        )
        return msgs

    def ground(
        self,
        task_prompt: str,
        frame_bgr: np.ndarray,
        tier: str = "l15",
        blacklisted_points: Optional[List[NormPoint]] = None,
        soft_prior_text: str = "",
    ) -> ActionSpec:
        backend = self.l15_backend if tier == "l15" else self.l2_backend
        msgs = self.build_messages(
            task_prompt,
            frame_bgr,
            blacklisted_points=blacklisted_points,
            is_zoom=False,
            soft_prior_text=soft_prior_text,
        )
        raw = backend.complete(msgs, frame_bgr, False)
        details = parse_vlm_action_details(raw)
        action, pt, conf = details["action"], details["point"], details["conf"]
        end_pt, input_text = details["end_point"], details["text"]
        duration_ms, keycode = details["duration_ms"], details["keycode"]
        zoom_refined = False

        # Secondary 1/2 zoom-in refinement when confidence < 0.75
        if conf < self.zoom_conf_threshold and action in (ActionType.TAP, ActionType.LONG_PRESS, ActionType.SWIPE):
            zoom_box = compute_half_zoom_box(pt)
            crop_bgr, actual_box = crop_image_by_norm_box(frame_bgr, zoom_box)
            zoom_msgs = self.build_messages(task_prompt, crop_bgr, blacklisted_points=None, is_zoom=True)
            raw_zoom = backend.complete(zoom_msgs, crop_bgr, True)
            zdet = parse_vlm_action_details(raw_zoom)
            z_act, z_conf = zdet["action"], zdet["conf"]
            if z_act in (
                ActionType.DONE,
                ActionType.BACK,
                ActionType.HOME,
                ActionType.ENTER,
                ActionType.KEYEVENT,
                ActionType.INPUT,
                ActionType.WAIT,
            ):
                action = z_act
                input_text = zdet["text"] or input_text
                duration_ms = zdet["duration_ms"] or duration_ms
                keycode = zdet["keycode"] or keycode
                conf = max(conf, z_conf)
            else:
                pt = backproject_local_to_global(zdet["point"], actual_box)
                conf = max(conf, z_conf)
            zoom_refined = True

        self.history_summaries.append(f"{tier}:{action.value}@{pt.to_grid1000()}(conf={conf:.2f})")
        return ActionSpec(
            action=action,
            point=pt,
            end_point=end_pt,
            text=input_text,
            conf=conf,
            source_layer=tier,
            reason=task_prompt,
            meta={"zoom_refined": zoom_refined, "hint_applicable": details.get("hint_applicable")},
            duration_ms=duration_ms,
            keycode=keycode,
        )

    def record_outcome(self, outcome: str) -> None:
        if self.history_summaries:
            self.history_summaries[-1] = f"{self.history_summaries[-1]} -> {outcome}"
