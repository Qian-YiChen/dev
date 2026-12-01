import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from tools.world_map.__main__ import export
from tools.world_map.scan import Viewport
from tools.world_map.stitch import Mosaic


class BoundaryExportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        self.enterContext(patch("tools.world_map.__main__.save_annotations"))
        self.valid = np.ones((50, 70), dtype=bool)
        self.valid[30:34, 50:54] = False
        self.origin = (-19, 31)
        # Canvas pixels [6..30] x [8..24] in coordinates relative to the first viewport.
        self.boundary = {"phase": "complete", "status": "closed", "open_endpoints": [], "junctions": [],
                         "unresolved_components": 0, "interior_unobserved_after_fill": 0,
                         "interior_pixels": 345, "polygon_map_pixels": [[-13, 39], [11, 39], [11, 55], [-13, 55]]}

    def save(self, *, interior_copy=False):
        mosaic = Mosaic()
        pixels = np.arange(self.valid.size * 3, dtype=np.uint8).reshape(*self.valid.shape, 3)
        mosaic.add(pixels, *self.origin, mask=self.valid)
        scan = SimpleNamespace(shape=self.valid.shape, viewport=Viewport(0, 0, 70, 50), moves=4,
                               positions=[self.origin], rows=1, failed_pair=None, mosaic=mosaic,
                               finished=True, grid_ids=[(0, 0)], verify_frame=None, pan=None,
                               boundary_report=self.boundary)
        complete = export(scan, self.out, self.out, interior_copy=interior_copy)
        return complete, json.loads((self.out / "capture.json").read_text(encoding="utf-8"))

    def test_external_enclosed_hole_does_not_invalidate_verified_target(self):
        ok, report = self.save()
        self.assertTrue(ok)
        self.assertEqual(report["scope"], "red_boundary")
        self.assertNotIn("boundary_crop", report)
        self.assertFalse((self.out / "map-interior.png").exists())
        self.assertEqual(report["interior_uncovered_pixels"], 16)
        self.assertEqual(report["boundary_uncovered_pixels"], 0)
        image = cv2.imread(str(self.out / "map.png"), cv2.IMREAD_UNCHANGED)
        self.assertEqual(image[32, 52, 3], 0)
        self.assertEqual(image[11, 12, 3], 255)

    def test_final_pixels_override_an_inaccurate_complete_report(self):
        self.valid[13:16, 20:23] = False
        ok, report = self.save()
        self.assertFalse(ok)
        self.assertEqual(report["boundary_uncovered_pixels"], 9)
        self.assertIn("9", report["error"])
        self.assertTrue((self.out / "partial.png").exists())
        self.assertFalse((self.out / "map-interior.png").exists())

    def test_interior_crop_preserves_concave_polygon_and_native_pixels_at_canvas_offset(self):
        polygon = np.array([[6, 8], [30, 8], [30, 14], [14, 14], [14, 24], [6, 24]], dtype=np.int32)
        self.boundary["polygon_map_pixels"] = (polygon + self.origin).tolist()
        ok, report = self.save(interior_copy=True)
        self.assertTrue(ok)
        self.assertEqual(report["origin"], list(self.origin))
        self.assertEqual(report["size"], [70, 50])
        crop = report["boundary_crop"]
        self.assertEqual(crop, {"file": "map-interior.png", "offset_in_map": [6, 8], "size": [25, 17]})
        native = cv2.imread(str(self.out / "map.png"), cv2.IMREAD_UNCHANGED)[8:25, 6:31, :3]
        cut = cv2.imread(str(self.out / crop["file"]), cv2.IMREAD_UNCHANGED)
        expected = np.ones((17, 25), bool)
        expected[7:, 9:] = False
        np.testing.assert_array_equal(cut[:, :, 3], expected.astype(np.uint8) * 255)
        np.testing.assert_array_equal(cut[expected, :3], native[expected])
        self.assertFalse(cut[~expected].any())

    def test_missing_closure_fill_or_polygon_evidence_stays_partial(self):
        for field in ("open_endpoints", "interior_unobserved_after_fill", "polygon_map_pixels"):
            with self.subTest(field=field):
                value = self.boundary.pop(field)
                ok, report = self.save()
                self.assertFalse(ok)
                self.assertIsNone(report["boundary_uncovered_pixels"])
                self.boundary[field] = value

    def test_out_of_bounds_polygon_is_not_silently_clipped(self):
        self.boundary["polygon_map_pixels"][0][0] = -1000
        ok, report = self.save()
        self.assertFalse(ok)
        self.assertIn("超出", report["error"])

    def test_rejected_first_view_preserves_reason_and_redacts_only_saved_copy(self):
        frame = np.full((200, 320, 3), 124, dtype=np.uint8)
        scan = SimpleNamespace(shape=frame.shape[:2], viewport=Viewport(0, 0, 320, 200),
                               moves=0, positions=[], rows=0, rejected_frame=frame)
        self.assertFalse(export(scan, self.out, self.out, error="缩放未达到最大"))
        saved = cv2.imread(str(self.out / "viewport-rejected.png"))
        self.assertTrue((saved[199, 30] == 0).all())
        self.assertTrue((frame[199, 30] == 124).all())
        report = json.loads((self.out / "capture.json").read_text(encoding="utf-8"))
        self.assertEqual(report["rejected_viewport"], {"file": "viewport-rejected.png", "reason": "缩放未达到最大"})
