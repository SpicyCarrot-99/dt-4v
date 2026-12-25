"""Offline closed-loop replay evaluator: Pure VLM baseline vs DT-4V v3.1."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.common.coords import NormPoint
from bench.replay_fixture import TASKS, ReplayScene, locate, visible_goal
from src.common.imaging import compute_grid_sig_384, compute_phash64
from src.common.types import ForegroundApp, FramePacket
from src.l0_bus.interfaces import ProtocolBus, TouchBus, VideoSource
from src.l0_bus.ring_buffer import LatestFrameRingBuffer
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.runner import TrackBRunner
from src.track_b.skill_cards import SkillCard, SkillCardStore, SkillStep
from src.track_b.vlm_escalator import MockVLMBackend, VLMEscalator


class _ReplayVideo(VideoSource):
    def __init__(self) -> None:
        self.rb = LatestFrameRingBuffer()
        self.scene = ReplayScene()
        self.reset()

    def reset(self) -> None:
        self.scene.reset()
        self.rb.push(self.scene.frame)

    def tap(self, pt: NormPoint) -> None:
        self.scene.tap(*pt.to_pixel(*self.get_resolution()))
        self.rb.push(self.scene.frame)

    def reached(self, key: str) -> bool:
        pkt = self.rb.get_latest()
        return pkt is not None and visible_goal(pkt.frame, key, self.scene.viewport)

    def start(self) -> None: pass
    def stop(self) -> None: pass
    def get_latest_frame(self) -> Optional[FramePacket]: return self.rb.get_latest()
    def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]:
        # Replay redraw: supply a genuinely newer frame of the same scene to the settle detector.
        if self.rb.seq <= after_seq:
            self.rb.push(self.scene.frame)
        return self.rb.get_latest()
    def get_resolution(self) -> Tuple[int, int]: return self.scene.width, self.scene.height


class _ReplayTouch(TouchBus):
    def __init__(self, video: _ReplayVideo) -> None:
        self.video = video

    def tap(self, pt: NormPoint, humanize: bool = False) -> None:
        self.video.tap(pt)

    def swipe(self, *a, **kw) -> None: pass
    def press_back(self) -> None: pass
    def inject_text(self, text: str) -> None: pass


class _ReplayProto(ProtocolBus):
    def launch_intent(self, uri_or_component: str) -> bool: return True
    def get_foreground_app(self) -> ForegroundApp: return ForegroundApp("com.example.settings", ".Main")


def run_eval() -> Dict[str, object]:
    tasks = TASKS

    with tempfile.TemporaryDirectory() as td:
        # 1. Pure VLM baseline (no L1 UTG, no Soft Priors)
        vlm_calls_base = 0
        base_ok = 0

        def base_handler(prompt: str, img: np.ndarray, is_zoom: bool) -> str:
            nonlocal vlm_calls_base
            vlm_calls_base += 1
            return json.dumps({"action": "tap", "xy": locate(prompt, img), "conf": 0.92})

        utg_base = SQLiteUTG(str(Path(td) / "base.db"))
        vid_b = _ReplayVideo()
        vlm_b = VLMEscalator(MockVLMBackend(base_handler), MockVLMBackend(base_handler))
        runner_b = TrackBRunner(
            vid_b, _ReplayTouch(vid_b), _ReplayProto(), utg_base, vlm=vlm_b,
            humanize=False, enable_shell=False, enable_soft_priors=False,
        )
        runner_b.settle.settle_s = 0.0
        for ik, pr in tasks:
            vid_b.reset()
            r = runner_b.run_step(ik, pr, force_tier="l15")
            if r.success and vid_b.reached(ik):
                base_ok += 1
        utg_base.close()

        # 2. DT-4V v3.1 (L1 + SkillCard Soft Priors + Strict L1)
        vlm_calls_v31 = 0
        v31_ok = 0
        l1_hits = 0
        soft_prior_hits = 0

        def v31_handler(prompt: str, img: np.ndarray, is_zoom: bool) -> str:
            nonlocal vlm_calls_v31, soft_prior_hits
            vlm_calls_v31 += 1
            if "SoftPrior:" in prompt:
                soft_prior_hits += 1
            return json.dumps({"action": "tap", "xy": locate(prompt, img), "conf": 0.95, "hint_applicable": False})

        utg_v31 = SQLiteUTG(str(Path(td) / "v31.db"))
        vid_v = _ReplayVideo()
        pkt = vid_v.get_latest_frame()
        sid = utg_v31.upsert_state(
            "com.example.settings", ".Main", compute_phash64(pkt.frame),
            grid_sig_384=compute_grid_sig_384(pkt.frame),
        )
        # Seed 4 high-confidence L1 edges (n_eff >= 10, p_route >= 0.70)
        for ik, pr in tasks[:4]:
            x, y = locate("Goal: " + pr + ".", pkt.frame)
            utg_v31.upsert_edge(sid, ik, "tap", NormPoint(x / 1000, y / 1000), confidence=0.95)
            for _ in range(12):
                utg_v31.record_edge_success(sid, ik)

        # Seed 1 certified SkillCard for remaining tasks
        store = SkillCardStore(utg_v31.conn)
        store.upsert_skill_card(
            SkillCard(
                skill_id="sk_replay",
                package="com.example.settings",
                activity=".Main",
                title="Settings Nav",
                fgse_passed=True,
                steps=[SkillStep(0, "open_storage", "tap", "Tap Storage")],
            )
        )

        vlm_v = VLMEscalator(MockVLMBackend(v31_handler), MockVLMBackend(v31_handler))
        runner_v = TrackBRunner(
            vid_v, _ReplayTouch(vid_v), _ReplayProto(), utg_v31, vlm=vlm_v,
            humanize=False, strict_l1_gate=True, enable_soft_priors=True,
        )
        runner_v.settle.settle_s = 0.0
        for ik, pr in tasks:
            vid_v.reset()
            r = runner_v.run_step(ik, pr)
            if r.success and vid_v.reached(ik):
                v31_ok += 1
            if r.layer_used == "l1_utg":
                l1_hits += 1

        falsifications_caught = store.list_skill_cards(only_certified=False)[0].falsified_count
        utg_v31.close()

    reduction = ((vlm_calls_base - vlm_calls_v31) / float(max(1, vlm_calls_base))) * 100.0
    base_rate = base_ok / float(len(tasks))
    v31_rate = v31_ok / float(len(tasks))
    passed = (vlm_calls_v31 < vlm_calls_base) and (l1_hits >= 4) and (base_ok == v31_ok == len(tasks))
    return {
        "scope": "synthetic replay only; mock-call counts are not device success or monetary cost",
        "tasks_total": len(tasks),
        "vlm_calls_baseline": vlm_calls_base,
        "vlm_calls_v31": vlm_calls_v31,
        "vlm_reduction_pct": round(reduction, 2),
        "l1_hits": l1_hits,
        "soft_prior_hits": soft_prior_hits,
        "falsifications_caught": falsifications_caught,
        "baseline_success_rate": round(base_rate, 4),
        "v31_success_rate": round(v31_rate, 4),
        "passed": bool(passed),
    }


if __name__ == "__main__":
    res = run_eval()
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["passed"] else 1)
