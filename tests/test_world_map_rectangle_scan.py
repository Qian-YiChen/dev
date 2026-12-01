import unittest
from unittest.mock import patch

import numpy as np

from tests.test_world_map_scan import MapClient
from tools.world_map.rectangle_scan import RectangleScan, audit_rectangle_coverage, reachable_footprint
from tools.world_map.scan import ScanError, Viewport


def setup_scan(game, **kwargs):
    frame = game.frame()
    viewport = Viewport.from_fractions(frame.shape, (0, 0, 1, 1))
    return RectangleScan(game, frame, viewport, log=lambda _: None, **kwargs)


class TestWorldMapRectangleScan(unittest.TestCase):
    def test_union_of_reachable_masks_preserves_outer_notches(self):
        mask = np.array([[0, 0, 1, 1, 0], [0, 1, 0, 1, 1], [0, 0, 1, 1, 0]], dtype=bool)
        actual, bounds = reachable_footprint(mask, (-7, -10, -4, -8))
        expected = np.zeros((5, 8), dtype=bool)
        for y in range(3):
            for x in range(4):
                expected[y:y+3, x:x+5] |= mask
        self.assertEqual(bounds, (-6, -10, 1, -5))
        np.testing.assert_array_equal(actual, expected[:, 1:])

    def test_perimeter_then_fill_all_native_observable_pixels_and_audit_alpha(self):
        game = MapClient()
        scan = setup_scan(game)
        initial_x, initial_y = game.x, game.y
        phases = []
        record = scan._record

        def watch():
            phases.append(scan.rectangle_report["phase"])
            if phases[-1] == "fill":
                self.assertTrue(scan.rectangle_report["closure_verified"])
                self.assertEqual(len(scan.rectangle_report["perimeter"]), 4)
            record()

        with patch.object(scan, "_record", side_effect=watch):
            scan.run()
        report = scan.rectangle_report
        self.assertTrue(scan.finished)
        self.assertIn("fill", phases)
        self.assertEqual(list(report["perimeter"]), ["top", "right", "bottom", "left"])
        self.assertEqual(report["limits"], (-initial_x, -initial_y,
                         game.world.shape[1]-game.width-initial_x, game.world.shape[0]-game.height-initial_y))
        image, coverage, origin = scan.mosaic.render()
        self.assertEqual(origin, (-initial_x, -initial_y))
        np.testing.assert_array_equal(image[coverage], game.world[coverage])
        self.assertEqual(scan.validate_coverage(coverage, origin), (0, None))
        # Independently enumerate the ground truth from every possible physical camera origin.
        expected = np.zeros(game.world.shape[:2], dtype=bool)
        for y in range(game.world.shape[0]-game.height+1):
            for x in range(game.world.shape[1]-game.width+1):
                expected[y:y+game.height, x:x+game.width] |= scan.mask
        np.testing.assert_array_equal(coverage, expected)
        damaged = coverage.copy()
        damaged[120:132, 112:117] = False
        self.assertEqual(audit_rectangle_coverage(report, damaged, origin, scan.mask)[0], 60)
        self.assertEqual(audit_rectangle_coverage(report, damaged[:1], origin, scan.mask)[0],
                         int(np.count_nonzero(expected)))
        report["perimeter"]["right"]["outward_stop"] = False
        self.assertIsNone(scan.validate_coverage(coverage, origin)[0])

    def test_frozen_camera_cannot_enter_fill_or_claim_rectangle(self):
        game = MapClient()
        scan = setup_scan(game)
        with patch.object(game, "drag"), self.assertRaisesRegex(ScanError, "移动距离"):
            scan.run()
        self.assertFalse(scan.finished)
        self.assertIsNone(scan.rectangle_report["limits"])
        self.assertNotIn("closure_verified", scan.rectangle_report)

    def test_budget_keeps_partial_perimeter_without_filling(self):
        game = MapClient()
        scan = setup_scan(game, max_moves=4)
        with self.assertRaisesRegex(ScanError, "上限"):
            scan.run()
        image, coverage, origin = scan.mosaic.render()
        self.assertTrue(np.any(coverage))
        self.assertFalse(scan.finished)
        self.assertIsNone(scan.validate_coverage(coverage, origin)[0])
        self.assertEqual(image.shape[:2], coverage.shape)

    def test_interior_stroke_blocked_at_three_contacts_defers_target_and_recovers(self):
        game = MapClient()
        scan = setup_scan(game)
        drag = game.drag
        blocked = []
        messages = []
        scan.log = messages.append

        def occasionally_block(start, end):
            if scan.rectangle_report["phase"] == "fill" and len(blocked) < 3:
                blocked.append(start)
            else:
                drag(start, end)

        with patch.object(game, "drag", side_effect=occasionally_block):
            scan.run()
        self.assertEqual(len(set(blocked)), 3)
        self.assertTrue(any("暂缓" in message for message in messages))
        self.assertTrue(scan.finished)
        _, coverage, origin = scan.mosaic.render()
        self.assertEqual(scan.validate_coverage(coverage, origin), (0, None))

    def test_mismatched_corner_limits_cannot_enter_fill(self):
        game = MapClient()
        scan = setup_scan(game)
        drag = game.drag

        def irregular_limit(start, end):
            drag(start, end)
            if game.y > 100:
                game.x = max(35, game.x)

        with patch.object(game, "drag", side_effect=irregular_limit), self.assertRaises(ScanError):
            scan.run()
        self.assertFalse(scan.finished)
        self.assertEqual(scan.rectangle_report["phase"], "perimeter")
        self.assertIsNone(scan.rectangle_report["limits"])

    def test_pure_star_field_is_unverified_not_a_physical_stop(self):
        game = MapClient()
        game.world[:] = (18, 21, 24)
        scan = setup_scan(game)
        with self.assertRaisesRegex(ValueError, "星空"):
            scan.run()
        self.assertFalse(scan.finished)
        self.assertIsNone(scan.rectangle_report["limits"])
