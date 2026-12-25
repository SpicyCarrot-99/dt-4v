"""Offline regression tests; no device or live VLM."""
import unittest
from unittest.mock import patch

import numpy as np

from bench import eval_replay as ev
from bench.replay_fixture import TASKS, ReplayScene, locate, visible_goal
from src.common.coords import NormPoint


class ReplayGoalTests(unittest.TestCase):
    def test_all_labels_and_letterbox(self):
        for size, viewport in [((200, 400), (0, 0, 200, 400)),
                               ((400, 200), (84, 8, 316, 192))]:
            scene = ReplayScene(*size, viewport)
            for key, label in TASKS:
                with self.subTest(size=size, key=key):
                    scene.reset()
                    start = scene.frame.copy()
                    scene.tap(0, 0)  # margin or letterbox, not an interactive point
                    self.assertTrue(np.array_equal(scene.frame, start))
                    x, y = locate("Goal: " + label + ".", start)
                    scene.tap(*NormPoint(x/1000, y/1000).to_pixel(*size))
                    self.assertTrue(visible_goal(scene.frame, key, viewport))
                    for other, _ in TASKS:
                        if other != key:
                            self.assertFalse(visible_goal(scene.frame, other, viewport))

    def test_transition_is_not_the_goal(self):
        scene = ReplayScene()
        key = TASKS[0][0]
        # Separate a changing menu, the adjacent destination and an obscured destination.
        animated = scene.frame.copy()
        animated[120:200, 20:120] = 128
        self.assertFalse(visible_goal(animated, key, scene.viewport))
        for i in (1, 0):
            scene.reset()
            l, t, _, _ = scene.buttons[i]
            scene.tap(l, t)
            self.assertEqual(visible_goal(scene.frame, key, scene.viewport), i == 0)
        popup = scene.frame.copy()
        popup[140:260, 35:165] = 16
        self.assertFalse(visible_goal(popup, key, scene.viewport))

    def test_broken_actuator_fails_whole_benchmark(self):
        for name, xy in (("origin", (0, 0)), ("first button only", (0.26, 0.22))):
            with self.subTest(name=name), patch.object(
                ev._ReplayTouch, "tap", lambda bus, point, humanize=False: bus.video.tap(NormPoint(*xy))
            ):
                result = ev.run_eval()
                self.assertFalse(result["passed"])
                ceiling = 0 if name == "origin" else 1/6 + 0.0001
                self.assertLessEqual(result["baseline_success_rate"], ceiling)
                self.assertLessEqual(result["v31_success_rate"], ceiling)
