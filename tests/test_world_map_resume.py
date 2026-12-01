import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tests.test_world_map_boundary_scan import example
from tools.world_map.__main__ import export
from tools.world_map.boundary_scan import BoundaryScan
from tools.world_map.resume import resume_boundary
from tools.world_map.scan import ScanError


class BoundaryResumeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name)
        old = self.old = example()
        old.verify_frame = lambda frame: None
        old.begin()
        old.boundary_report["seed"] = old._observe().seed
        old.move_neighbor((0, 1))
        old._observe()
        old.move_neighbor((1, 0))
        old._observe()
        with patch("tools.world_map.__main__.save_annotations"):
            export(old, self.source, self.source, error="本轮中断")

    def fresh(self, frame=None):
        old = self.old
        return BoundaryScan(old.game, old.game.frame() if frame is None else frame, old.viewport, log=lambda _: None,
                            mask_factory=old.mask_factory, verify_frame=old.verify_frame)

    def test_rejoins_saved_grid_and_preserves_native_pixels_and_seed(self):
        self.old.game.x -= 11
        self.old.game.y -= 7
        new = self.fresh()
        report_bytes = (self.source / "capture.json").read_bytes()
        resume_boundary(new, self.source)
        self.assertEqual(new.grid_cell, (1, 1))
        self.assertEqual(new.positions, self.old.positions)
        self.assertEqual(new.boundary_report["resume"]["fresh_pose_check"], "stationary")
        self.assertEqual(new.boundary_report["seed"], self.old.boundary_report["seed"])
        a, valid, origin = new.mosaic.render()
        b, previous, old_origin = self.old.mosaic.render()
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(valid, previous)
        self.assertEqual(origin, old_origin)
        self.assertEqual(report_bytes, (self.source / "capture.json").read_bytes())
        new.go_to((0, 0))
        self.assertEqual(new.grid_cell, (0, 0))

    def test_camera_that_moves_during_import_rejoins_using_latest_frame(self):
        scan = self.fresh()
        game = scan.game
        # Simulate a two-axis camera change to the seed cell after the old
        # location passed global matching, while the final saved tile is read.
        last = self.old.positions[-1]
        make_view = scan._make_view

        def import_view(tile, mask, position):
            if position == last:
                game.x -= last[0]
                game.y -= last[1]
            return make_view(tile, mask, position)

        with patch.object(scan, "_make_view", side_effect=import_view), patch.object(game, "drag") as drag:
            resume_boundary(scan, self.source)
        drag.assert_not_called()
        self.assertEqual(scan.grid_cell, (0, 0))
        np.testing.assert_array_equal(scan.tile, game.frame())
        self.assertEqual(scan.boundary_report["resume"]["fresh_pose_check"], "global_relocalization")

    def test_unrelated_post_import_frame_stops_without_dragging_or_committing(self):
        scan = self.fresh()
        unknown = np.random.default_rng(615).integers(0, 256, scan.tile.shape, dtype=np.uint8)
        with patch.object(scan.game, "frame", return_value=unknown), patch.object(scan.game, "drag") as drag:
            with self.assertRaisesRegex(ScanError, "独立唯一|多个旧图"):
                resume_boundary(scan, self.source)
        drag.assert_not_called()
        self.assertFalse(scan.positions)

    def test_unrelated_current_view_cannot_import_grid(self):
        new = self.fresh(np.random.default_rng(435).integers(0, 256, self.old.game.frame().shape, dtype=np.uint8))
        with self.assertRaisesRegex(ScanError, "独立唯一|多个旧图"):
            resume_boundary(new, self.source)
        self.assertFalse(new.positions)

    def test_restores_direction_anchors_in_world_coordinates_and_rejects_unseen_anchor(self):
        manifest = self.source / "capture.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        direction = {"cut": [75, 80], "start": [75, 8], "return_end": [75, 170]}
        data["boundary"]["trace_direction"] = direction
        manifest.write_text(json.dumps(data), encoding="utf-8")
        scan = resume_boundary(self.fresh(), self.source)
        self.assertEqual(scan.boundary_report["trace_direction"], {k: tuple(v) for k, v in direction.items()})

        direction["return_end"] = [10000, 170]
        manifest.write_text(json.dumps(data), encoding="utf-8")
        scan = self.fresh()
        with self.assertRaisesRegex(ScanError, "锚点不在已拍覆盖区域"):
            resume_boundary(scan, self.source)
        self.assertFalse(scan.positions)

    def test_modified_coverage_or_missing_maximum_verification_is_rejected(self):
        png = self.source / "partial.png"
        pixels = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        self.assertEqual(pixels.shape[2], 4)
        pixels[12, 20, 3] ^= 255
        cv2.imencode(".png", pixels)[1].tofile(png)
        fresh = self.fresh()
        with self.assertRaisesRegex(ScanError, "蒙版"):
            resume_boundary(fresh, self.source)
        manifest = self.source / "capture.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data.pop("zoom_verified_each_frame")
        manifest.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ScanError, "倍率"):
            resume_boundary(fresh, self.source)

    def test_unsubstantiated_historical_seed_never_commits_old_pixels(self):
        manifest = self.source / "capture.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["boundary"]["seed"] = [4000, 4000]
        manifest.write_text(json.dumps(data), encoding="utf-8")
        fresh = self.fresh()
        with self.assertRaisesRegex(ScanError, "种子"):
            resume_boundary(fresh, self.source)
        self.assertFalse(fresh.positions)
