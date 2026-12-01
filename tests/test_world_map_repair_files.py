import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tools.world_map import repair_files
from tools.world_map.__main__ import write_json, write_png
from tools.world_map.repair_files import read_repair, write_repair


class RepairFileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "成品"
        self.source.mkdir()
        self.original = np.random.default_rng(314).integers(0, 256, (32, 48, 4), dtype=np.uint8)
        self.original[:, :, 3] = 255
        self.original[:2, :, 3] = 0
        self.polygon = np.array([[4, 5], [27, 5], [27, 13], [14, 13], [14, 23], [4, 23]], np.int32)
        mask = np.zeros(self.original.shape[:2], np.uint8)
        cv2.fillPoly(mask, [self.polygon], 1)
        self.inside = mask.astype(bool)
        self.cut = cv2.copyTo(self.original, mask)[5:24, 4:28]
        origin = [-18, 60]
        self.report = {
            "status": "complete", "scope": "red_boundary", "map_content": "clean",
            "zoom_verified_each_frame": True, "landmark_layers": {"all_off": True},
            "size": [48, 32], "origin": origin,
            "boundary_crop": {"file": "map-interior.png", "offset_in_map": [4, 5], "size": [24, 19]},
            "boundary": {"phase": "complete", "status": "closed", "open_endpoints": [], "junctions": [],
                         "unresolved_components": 0, "interior_unobserved_after_fill": 0,
                         "interior_pixels": int(mask.sum()), "polygon_map_pixels": (self.polygon + origin).tolist()},
        }
        write_json(self.source / "capture.json", self.report)
        write_png(self.source / "map.png", self.original)
        write_png(self.source / "map-interior.png", self.cut)
        self.edit = self.root / "圈内擦除.png"

    def test_erasure_and_rectangle_map_to_native_pixels_and_clip_at_concave_edges(self):
        edited = self.cut.copy()
        edited[7:13, 8:16, 3] = 17
        write_png(self.edit, edited)
        erased = read_repair(self.source, edited=self.edit)
        rectangle = read_repair(self.source, rect=[8, 7, 8, 6])
        expected = np.zeros(self.inside.shape, bool)
        expected[12:18, 12:20] = self.inside[12:18, 12:20]
        np.testing.assert_array_equal(rectangle.target, expected)
        np.testing.assert_array_equal(erased.target, expected)
        negative = read_repair(self.source, rect=[-3, -3, 4, 4])
        self.assertEqual(np.argwhere(negative.target).tolist(), [[5, 4]])

    def test_invalid_or_shifted_edits_and_empty_selections_are_rejected(self):
        shifted = np.roll(self.cut, 1, axis=1)
        for edited in (self.cut, self.cut[1:], self.cut[:, :, :3], shifted):
            with self.subTest(shape=edited.shape):
                write_png(self.edit, edited)
                with self.assertRaises(ValueError):
                    read_repair(self.source, edited=self.edit)
        with self.assertRaises(ValueError):
            read_repair(self.source, rect=[-20, -20, 4, 4])
        self.report["boundary_crop"]["offset_in_map"] = [15, 5]
        write_json(self.source / "capture.json", self.report)
        with self.assertRaisesRegex(ValueError, "偏移"):
            read_repair(self.source, rect=[0, 0, 4, 4])

    def test_new_complete_capture_changes_only_selected_rgb_and_can_be_repaired_again(self):
        selection = read_repair(self.source, rect=[7, 8, 10, 7])
        replacement = np.full_like(self.original[:, :, :3], 140)
        out = write_repair(selection, replacement, self.root / "修补", details={"frames": 2})
        edited = read_repair(out, rect=[0, 0, 1, 1])
        self.assertEqual(edited.report["boundary"], self.report["boundary"])
        self.assertEqual(edited.report["repairs"][0]["selected_pixels"], int(selection.target.sum()))
        expected = self.original.copy()
        expected[selection.target, :3] = 140
        np.testing.assert_array_equal(edited.reference, expected)
        np.testing.assert_array_equal(cv2.imread(str(self.source / "map.png"), cv2.IMREAD_UNCHANGED), self.original)
        self.assertFalse((out / "map-interior.png").exists())
        self.assertNotIn("boundary_crop", edited.report)
        out = write_repair(selection, replacement, self.root / "修补及裁图", interior_copy=True)
        saved_cut = cv2.imdecode(np.fromfile(out / "map-interior.png", np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(saved_cut, cv2.copyTo(expected, self.inside.astype(np.uint8))[5:24, 4:28])

    def test_full_canvas_erasure_and_rect_keep_boundary_and_preexisting_alpha(self):
        edited = self.original.copy()
        edited[:11, 1:9, 3] = 0
        write_png(self.edit, edited)
        expected = np.zeros(self.inside.shape, bool)
        expected[2:11, 1:9] = True
        selection = read_repair(self.source, edited=self.edit)
        np.testing.assert_array_equal(selection.target, expected)
        np.testing.assert_array_equal(read_repair(self.source, map_rect=[1, -1, 8, 12]).target, expected)
        out = write_repair(selection, np.full_like(self.original[:, :, :3], 42), self.root / "全图")
        saved = read_repair(out, map_rect=[1, 2, 1, 1]).reference
        np.testing.assert_array_equal(saved[~expected], self.original[~expected])
        self.assertTrue((saved[expected, :3] == 42).all())
        np.testing.assert_array_equal(saved[:, :, 3], self.original[:, :, 3])
        self.assertTrue((expected & ~self.inside).any())

    def test_partial_or_failed_write_does_not_publish_a_capture_or_overwrite_source(self):
        selection = read_repair(self.source, rect=[0, 0, 4, 3])
        out = self.root / "result"
        partial = self.original.copy()
        partial[5, 4, 3] = 0
        with self.assertRaisesRegex(ValueError, "透明"):
            write_repair(selection, partial, out)
        with self.assertRaises(ValueError):
            write_repair(selection, self.original, self.source)
        with patch.object(repair_files, "write_json", side_effect=OSError("disk full")), self.assertRaises(OSError):
            write_repair(selection, self.original, out)
        self.assertFalse(out.exists())
        self.assertEqual(list(self.root.iterdir()), [self.source])
        self.assertEqual(json.loads((self.source / "capture.json").read_text(encoding="utf8")), self.report)
