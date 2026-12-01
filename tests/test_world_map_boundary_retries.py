import unittest
from unittest.mock import patch

import numpy as np

from tests.test_world_map_boundary_scan import example
from tools.world_map.boundary_scan import BoundaryScan, _ViewAttempts
from tools.world_map.scan import ScanError


class DeferredBoundaryViewTests(unittest.TestCase):
    def test_other_targets_then_new_approach_then_original_approach(self):
        blocked = ((0, 0), (1, 0))
        alternate = ((1, 1), (0, -1))
        fresh = ((0, 0), (0, 1))
        attempts = _ViewAttempts("trace", {}, BoundaryScan.directions)
        attempts.record(*blocked, "stationary_after_offset_retries", 3)
        first, second, last = list(attempts.exclusions())
        self.assertIn(blocked, first)
        self.assertIn(alternate, first)
        self.assertNotIn(fresh, first)
        self.assertIn(blocked, second)
        self.assertNotIn(alternate, second)
        self.assertNotIn(blocked, last)
        attempts.record(*alternate, None, 4)
        self.assertEqual(attempts.blocked, {})
        self.assertEqual(attempts.report["retries_used"], 1)
        self.assertEqual(attempts.report["events"][-1]["reason"], "reached")

    def test_permanent_fill_obstruction_stops_with_real_pixels_missing(self):
        scan = example()
        scan.begin()
        scan._observe()
        direction = (1, 0)
        source = (0, 0)
        available = scan._candidates
        inside = np.ones(scan.mask.shape, bool)
        covered = inside.copy()
        covered[50, scan.step_x+30] = False

        def right_only(exclusions):
            return [c for c in available(exclusions) if c[:2] == (source, direction)]

        with (patch.object(scan, "_candidates", side_effect=right_only),
              patch.object(scan, "move_neighbor", return_value="stationary_after_offset_retries") as move,
              self.assertRaisesRegex(ScanError, "仍有 1 个")):
            scan._fill(inside, covered, (0, 0))
        report = scan.boundary_report["view_retries"]["fill"]
        self.assertEqual(move.call_count, 1 + report["max_retries_per_cell"])
        self.assertEqual(len(scan.views), 1)
        self.assertEqual(scan.boundary_report["interior_unobserved_after_fill"], 1)
        self.assertFalse(scan.finished)

    def test_trace_gets_its_own_retry_budget_and_never_fills_an_open_ring(self):
        scan = example()
        with (patch.object(scan, "move_neighbor", return_value="stationary_after_two_drags"),
              patch.object(scan, "_fill") as fill, self.assertRaisesRegex(ScanError, "开口|分叉")):
            scan.run()
        fill.assert_not_called()
        trace = scan.boundary_report["view_retries"]["trace"]
        self.assertGreater(trace["retries_used"], 0)
        self.assertLessEqual(trace["retries_used"], trace["retry_budget"])
        self.assertEqual(scan.boundary_report["phase"], "trace")
        self.assertFalse(scan.finished)
        fill_schedule = _ViewAttempts("fill", scan.boundary_report, scan.directions)
        self.assertEqual(fill_schedule.report["retries_used"], 0)

    def test_spent_phase_budget_blocks_only_deferred_targets(self):
        attempts = _ViewAttempts("trace", {}, BoundaryScan.directions)
        budget = attempts.report["retry_budget"]
        edges = [((x, 0), (0, 1)) for x in range(budget+1)]
        for edge in edges:
            attempts.record(*edge, "stationary_after_offset_retries", 4)
        for edge in edges[:budget]:
            attempts.record(*edge, "stationary_after_offset_retries", 4)
        excluded, = attempts.exclusions()
        self.assertIn(edges[-1], excluded)
        self.assertIn(((budget, 2), (0, -1)), excluded)
        self.assertNotIn(((budget+1, 0), (0, 1)), excluded)

    def test_failed_return_can_be_deferred_only_at_a_pixel_verified_known_cell(self):
        scan = example()
        scan.verify_frame = lambda frame: None
        scan.begin()
        scan._observe()
        attempts = _ViewAttempts("fill", scan.boundary_report, scan.directions)
        error = ScanError("无法返回已确认的相邻格，已保存可信范围")
        with (patch.object(scan, "go_to", side_effect=error), patch.object(scan.game, "drag") as drag,
              patch.object(scan, "move_neighbor") as move):
            self.assertIsNone(scan._try_view((0, 0), (1, 0), attempts))
            self.assertEqual(attempts.report["events"][0]["reason"], "return_blocked_at_known_cell")
            scan.game.x += 16
            with self.assertRaisesRegex(ScanError, "无法返回"):
                scan._try_view((0, 0), (1, 0), attempts)
        drag.assert_not_called()
        move.assert_not_called()
        self.assertEqual(len(attempts.report["events"]), 1)
