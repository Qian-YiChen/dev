import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tools.world_map.scan import MapScan, ScanError, Viewport


class MapClient:
    def __init__(self):
        self.world = np.random.default_rng(19).integers(0, 256, (410, 620, 3), dtype=np.uint8)
        self.height, self.width = 210, 300
        self.x, self.y = 163, 35

    def frame(self):
        return self.world[self.y:self.y + self.height, self.x:self.x + self.width].copy()

    def drag(self, start, end):
        self.x = max(0, min(self.world.shape[1] - self.width, self.x + start[0] - end[0]))
        self.y = max(0, min(self.world.shape[0] - self.height, self.y + start[1] - end[1]))


def setup_scan(client, **kwargs):
    first = client.frame()
    viewport = Viewport.from_fractions(first.shape, (0, 0, 1, 1))
    kwargs.setdefault("mask_factory", lambda shape, *, frame: np.ones(shape[:2], dtype=bool))
    return MapScan(client, first, viewport, log=lambda _: None, **kwargs)


class TestWorldMapScan(unittest.TestCase):
    def test_both_retry_strokes_keep_the_vector_in_both_axes(self):
        from tools.world_map.pan import PanCalibration

        for dx, dy in ((50, 0), (-50, 0), (0, 50), (0, -50)):
            with self.subTest(command=(dx, dy)):
                game = MapClient()
                game.y = 95
                scan = setup_scan(game, pan=PanCalibration("left", 1, 1))
                gestures = []
                original = game.drag

                def drag(start, end, *, button):
                    gestures.append((start, end))
                    if len(gestures) == 3:
                        original(start, end)

                with patch.object(game, "drag", side_effect=drag):
                    self.assertTrue(scan._move(dx, dy))
                self.assertEqual(scan.moves, 3)
                self.assertEqual(len({start for start, _ in gestures}), 3)
                for start, end in gestures:
                    self.assertEqual((start[0] - end[0], start[1] - end[1]), (dx, dy))
                np.testing.assert_allclose((scan.x, scan.y), (dx, dy), atol=1)

    def test_rechecks_unreadable_indicator_without_dragging_or_accepting_rejected_pixels(self):
        client = MapClient()
        scan = setup_scan(client)
        invalid = np.zeros_like(client.frame())
        def verify(frame):
            if not frame.any():
                raise RuntimeError("滑块不可见")
        scan.verify_frame = verify
        with patch.object(client, "drag") as drag:
            recovered, _ = scan._view(invalid)
        drag.assert_not_called()
        np.testing.assert_array_equal(recovered, client.frame())
        with patch.object(client, "frame", return_value=invalid) as fresh, self.assertRaisesRegex(RuntimeError, "滑块"):
            scan._view(invalid)
        self.assertEqual(fresh.call_count, 2)
        np.testing.assert_array_equal(scan.rejected_frame, invalid)

    def test_clean_capture_cannot_resume_old_landmark_pixels(self):
        from tools.world_map.__main__ import parser, run

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.json"
            saved = {"scope": "red_boundary", "status": "incomplete"}
            args = parser().parse_args(["capture", "--resume", tmp])
            self.assertFalse(args.landmarks)
            with patch("tools.world_map.capture.GameMapWindow") as game:
                path.write_text(json.dumps(saved), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "地标显隐"):
                    run(args)
                saved["map_content"] = "clean"
                path.write_text(json.dumps(saved), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "全部关闭"):
                    run(args)
                game.assert_not_called()

    def test_stationary_frames_exhaust_distinct_press_points_without_recording_a_move(self):
        client = MapClient()
        scan = setup_scan(client)
        with patch.object(client, "drag") as drag:
            self.assertFalse(scan._move(0, scan.step_y))
        self.assertEqual(len({call.args[0] for call in drag.call_args_list}), 3)
        self.assertEqual((scan.moves, scan.x, scan.y), (3, 0, 0))

    def test_move_budget_blocks_input_before_another_drag(self):
        client = MapClient()
        scan = setup_scan(client, max_moves=1)
        with patch.object(client, "drag", wraps=client.drag) as drag:
            self.assertTrue(scan._move(scan.step_x, 0))
            with self.assertRaisesRegex(ScanError, "上限"):
                scan._move(0, scan.step_y)
        self.assertEqual(drag.call_count, 1)

    def test_finished_red_boundary_exports_landmarks_only_on_request(self):
        from tools.world_map.__main__ import export
        from tools.world_map.boundary_scan import BoundaryScan

        game = MapClient()
        noise = np.random.default_rng(24).integers(0, 70, game.world.shape[:2], dtype=np.uint8)
        game.world = np.stack((noise + 42, noise + 83, noise + 59), axis=2)
        cv2.rectangle(game.world, (game.x + 70, game.y + 50), (game.x + 220, game.y + 150), (75, 99, 186), 3)
        scan = BoundaryScan(game, game.frame(), Viewport(0, 0, game.width, game.height),
                            mask_factory=lambda shape, frame: np.ones(shape[:2], bool), log=lambda _: None)
        scan.run()
        for landmarks in (False, True):
            with self.subTest(landmarks=landmarks), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                self.assertTrue(export(scan, directory, directory / "catalog", landmarks=landmarks))
                self.assertEqual((directory / "annotated.png").exists(), landmarks)
                self.assertEqual((directory / "points.json").exists(), landmarks)
