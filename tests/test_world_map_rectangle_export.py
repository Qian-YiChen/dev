import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tests.test_world_map_scan import MapClient
from tools.world_map.__main__ import export, parser, run, write_png
from tools.world_map.mask import boundary_content_mask
from tools.world_map.pan import PanCalibration
from tools.world_map.rectangle_scan import RectangleScan
from tools.world_map.repair_files import read_repair, write_repair
from tools.world_map.scan import ScanError, Viewport


class RectangleExportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        self.game = MapClient()
        self.start = (self.game.x, self.game.y)

    def make_scan(self, max_moves=500):
        first = self.game.frame()
        scan = RectangleScan(self.game, first, Viewport(0, 0, self.game.width, self.game.height),
                             max_moves=max_moves, log=lambda _: None,
                             verify_frame=lambda frame: self.assertEqual(frame.shape, first.shape))
        scan.landmark_layers = {"all_off": True}
        return scan

    def test_finished_map_preserves_observable_pixels_and_can_be_repaired_again(self):
        scan = self.make_scan()
        scan.run()
        self.assertTrue(export(scan, self.out, self.out))
        report = json.loads((self.out / "capture.json").read_text(encoding="utf-8"))
        self.assertEqual(report["scope"], "camera_rectangle")
        self.assertEqual(report["rectangle_uncovered_pixels"], 0)
        self.assertFalse((self.out / "partial.png").exists())
        self.assertFalse((self.out / "map-interior.png").exists())

        # Independently project the HUD mask over every physically possible camera position.
        world = self.game.world
        height, width = world.shape[:2]
        dx, dy = width - self.game.width, height - self.game.height
        mask = np.zeros((height, width), np.uint8)
        mask[:self.game.height, :self.game.width] = boundary_content_mask((self.game.height, self.game.width))
        target = cv2.dilate(mask, np.ones((dy + 1, dx + 1), np.uint8), anchor=(dx, dy),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        image = cv2.imread(str(self.out / "map.png"), cv2.IMREAD_UNCHANGED)
        x = self.start[0] + report["origin"][0]
        y = self.start[1] + report["origin"][1]
        bounds = np.s_[y:y + image.shape[0], x:x + image.shape[1]]
        visible = image[:, :, 3] == 255
        self.assertEqual(np.count_nonzero(visible), np.count_nonzero(target))
        np.testing.assert_array_equal(visible, target[bounds])
        np.testing.assert_array_equal(image[visible, :3], world[bounds][visible])

        # Select the same native pixels with the alpha eraser and full-map coordinates.
        left, top = image.shape[1] // 2, image.shape[0] // 2
        rect = (left, top, 4, 3)
        patch = np.s_[top:top + 3, left:left + 4]
        edited = image.copy()
        edited[patch][:, :, 3] = 0
        edited_path = self.out / "erased.png"
        write_png(edited_path, edited)
        erased = read_repair(self.out, edited=edited_path)
        coords = read_repair(self.out, map_rect=rect)
        self.assertEqual(np.count_nonzero(erased.target), 12)
        np.testing.assert_array_equal(erased.target, coords.target)
        with self.assertRaisesRegex(ValueError, "--map-rect"):
            read_repair(self.out, rect=rect)
        masked_y, masked_x = np.argwhere(~visible)[0]
        with self.assertRaisesRegex(ValueError, "没有需要补拍"):
            read_repair(self.out, map_rect=(int(masked_x), int(masked_y), 1, 1))

        replacement = np.full_like(image, 255)
        replacement[:, :, :3] = (13, 29, 51)
        repaired_dir = write_repair(erased, replacement, self.out / "repaired")
        reread = read_repair(repaired_dir, map_rect=rect)
        expected = image.copy()
        expected[patch] = replacement[patch]
        np.testing.assert_array_equal(reread.reference, expected)
        np.testing.assert_array_equal(reread.target, erased.target)
        self.assertEqual(reread.report["repairs"][-1]["selected_pixels"], 12)
        np.testing.assert_array_equal(cv2.imread(str(self.out / "map.png"), cv2.IMREAD_UNCHANGED), image)

        # A claimed-complete canvas with a new transparent hole must also fail the repair audit.
        write_png(repaired_dir / "map.png", edited)
        with self.assertRaises(ValueError):
            read_repair(repaired_dir, map_rect=(left - 1, top, 1, 1))
        write_png(repaired_dir / "map.png", image[:, :, :3])
        with self.assertRaisesRegex(ValueError, "可拍范围之外"):
            read_repair(repaired_dir, map_rect=(int(masked_x), int(masked_y), 1, 1))

    def test_stopped_scan_publishes_its_partial_mosaic_only(self):
        scan = self.make_scan(max_moves=1)
        with self.assertRaises(ScanError) as stopped:
            scan.run()
        self.assertFalse(export(scan, self.out, self.out, error=str(stopped.exception)))
        report = json.loads((self.out / "capture.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["error"], str(stopped.exception))
        self.assertTrue((self.out / "partial.png").is_file())
        self.assertFalse((self.out / "map.png").exists())
        with self.assertRaisesRegex(ValueError, "已完成"):
            read_repair(self.out, map_rect=(50, 50, 4, 3))

    def test_rectangle_command_parks_before_calibration_and_rejects_a_persistent_panel(self):
        self.game.width, self.game.height = 410, 320
        game = self.enterContext(patch("tools.world_map.capture.GameMapWindow")).return_value.__enter__.return_value
        game.park_cursor_for_map = False
        panel_frames = []
        filtered_frames = []

        def frame():
            image = self.game.frame()
            # The corner stamp records the cursor state when this particular frame was taken.
            image[0, 0] = int(game.park_cursor_for_map)
            if game.drag.called:
                image[:, 3 * self.game.width // 4:] = 213
                panel_frames.append(image)
            return image

        def clean_filters(window, image, *, report):
            report["all_off"] = True
            filtered_frames.append(image)
            return image

        def calibrate(window, image, *, mask_factory):
            self.assertTrue(window.park_cursor_for_map)
            self.assertIsNot(image, filtered_frames[-1])
            self.assertTrue((image[0, 0] == 1).all())
            return PanCalibration("left", 1, 1)

        def recognize(regions):
            panel_title = "筛选" if (regions[3] == 213).all() else ""
            return [(text, 1.0) for text in ("冒险地图", "筛选", "世界地图", panel_title, "")]

        game.frame.side_effect = frame
        self.enterContext(patch("tools.world_map.landmark_filter.clean_filters", side_effect=clean_filters))
        pan = self.enterContext(patch("tools.world_map.pan.detect_pan", side_effect=calibrate))
        self.enterContext(patch("tools.world_map.legend._recognize", side_effect=recognize))
        zoom = self.enterContext(patch("tools.world_map.zoom.zoom_fraction", return_value=1.0))
        args = parser().parse_args(["capture", "--rectangle", "--out", str(self.out)])
        with self.assertRaisesRegex(ScanError, "侧栏"):
            run(args)

        pan.assert_called_once()
        game.drag.assert_called_once()
        self.assertEqual(len(panel_frames), 3)
        self.assertTrue(all(any(call.args[0] is image for call in zoom.call_args_list) for image in panel_frames))
        self.assertFalse(game.park_cursor_for_map)
        directory, = self.out.iterdir()
        report = json.loads((directory / "capture.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["scope"], "camera_rectangle")
        self.assertIn("侧栏", report["error"])
        self.assertEqual(report["tiles"], 1)
        self.assertEqual(report["rejected_viewport"]["reason"], report["error"])
        self.assertTrue((directory / report["rejected_viewport"]["file"]).is_file())
        self.assertFalse((directory / "map.png").exists())
        partial = cv2.imread(str(directory / "partial.png"), cv2.IMREAD_UNCHANGED)
        visible = partial[:, :, 3] == 255
        np.testing.assert_array_equal(visible, boundary_content_mask(self.game.frame().shape))
        np.testing.assert_array_equal(partial[visible, :3], self.game.frame()[visible])
