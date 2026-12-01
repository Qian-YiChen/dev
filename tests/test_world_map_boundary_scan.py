import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tests.test_world_map_scan import MapClient
from tools.world_map.boundary_scan import BoundaryScan
from tools.world_map.scan import ScanError, Viewport


def example(*, gap=False, line=True):
    game = MapClient()
    game.height, game.width = 190, 250
    game.x, game.y = 165, 350
    noise = np.random.default_rng(29).integers(0, 86, (940, 1150), dtype=np.uint8)
    game.world = np.stack((noise + 45, noise + 85, noise + 59), axis=2)
    if line:
        original = game.world.copy()
        cv2.rectangle(game.world, (240, 160), (890, 760), (75, 99, 186), 3)
        if gap:
            game.world[145:175, 520:541] = original[145:175, 520:541]
    return BoundaryScan(game, game.frame(), Viewport(0, 0, game.width, game.height),
                        mask_factory=lambda shape, frame: np.ones(shape[:2], bool),
                        log=lambda _: None, max_moves=600)


class BoundaryScanTests(unittest.TestCase):
    def test_known_cell_return_recovers_when_full_stroke_starts_on_a_landmark(self):
        scan = example()
        scan.begin()
        self.assertIsNone(scan.move_neighbor((0, 1)))
        source = (scan.game.x, scan.game.y)
        full_start, _ = scan.viewport.drag_points(0, -scan.step_y)
        dragged = []
        drag = scan.game.drag

        def skip_map_icon(start, end):
            dragged.append((start, end))
            if start != full_start:
                drag(start, end)

        with (patch.object(scan.game, "drag", side_effect=skip_map_icon),
              patch.object(scan, "_record", side_effect=AssertionError("return must not add a tile"))):
            scan.go_to((0, 0))
        self.assertEqual(scan.grid_cell, (0, 0))
        self.assertEqual(dragged[0][0], full_start)
        self.assertNotEqual(dragged[1][0], full_start)
        self.assertEqual(dragged[1][0][1] - dragged[1][1][1], -scan.step_y)
        self.assertEqual(dragged[1][0][1], dragged[0][0][1])
        np.testing.assert_allclose((scan.game.x, scan.game.y), (source[0], source[1]-scan.step_y), atol=1)
        self.assertEqual(scan.grid_ids, [(0, 0), (0, 1)])

    def test_verified_small_residual_keeps_actual_return_coordinates(self):
        scan = example()
        scan.begin()
        x, y = scan.game.x, scan.game.y
        scan.game.x, scan.game.y = x+2, y-1
        scan.tile, scan.mask = scan._view(scan.game.frame())
        scan.x, scan.y = 2, -1
        with patch.object(scan.game, "drag") as drag:
            scan._back_to((0, 0))
        drag.assert_not_called()
        np.testing.assert_allclose((scan.x, scan.y), (2, -1), atol=0.1)

    def test_stationary_drag_on_interactive_landmark_uses_a_different_start(self):
        scan = example()
        scan.begin()
        original = scan.game.drag
        blocked_start, _ = scan.viewport.drag_points(0, scan.step_y)

        def drag(start, end):
            if start != blocked_start:
                original(start, end)

        with patch.object(scan.game, "drag", side_effect=drag):
            self.assertIsNone(scan.move_neighbor((0, 1)))
        self.assertEqual(scan.grid_cell, (0, 1))
        self.assertAlmostEqual(scan.y, scan.step_y, delta=1)

    def test_diagonal_drift_rejoins_before_retrying_the_requested_neighbor(self):
        scan = example()
        scan.verify_frame = lambda frame: None
        scan.begin()
        game = scan.game
        drag = game.drag
        commands = []

        def drift_once(start, end):
            commands.append((start[0]-end[0], start[1]-end[1]))
            if len(commands) == 1:
                game.x += 34
                game.y -= 60
            else:
                drag(start, end)

        with patch.object(game, "drag", side_effect=drift_once):
            self.assertIsNone(scan.move_neighbor((1, 0)))
        rec, = scan.boundary_report["registration_recoveries"]
        np.testing.assert_allclose(rec["measured_origin"], (34, -60), atol=0.65)
        self.assertGreaterEqual(rec["independent_matching_patches"], 3)
        self.assertEqual(commands[1], (0, 60))  # Measured vertical correction on a horizontal request.
        self.assertEqual(commands[-1], commands[0])
        self.assertEqual(scan.grid_ids, [(0, 0), (1, 0)])
        self.assertEqual(scan.grid_bounds[(1, 0)][:2], (scan.step_x, 0))

    def test_unmatched_fresh_frames_never_issue_a_nominal_reverse_drag(self):
        scan = example()
        scan.verify_frame = lambda frame: None
        scan.begin()
        with (patch.object(scan.game, "drag") as drag,
              patch.object(scan.game, "frame", return_value=np.zeros_like(scan.tile)),
              self.assertRaisesRegex(ScanError, "未能安全返回")):
            scan.move_neighbor((1, 0))
        self.assertEqual(drag.call_count, 1)
        self.assertEqual(scan.grid_ids, [(0, 0)])
        self.assertEqual(scan.boundary_report["registration_recoveries"][-1]["result"], "not_recovered")

    def test_seed_on_a_wide_cap_locks_an_interior_centerline_cut(self):
        scan = example()
        stroke = np.zeros((90, 160), np.uint8)
        cv2.circle(stroke, (40, 40), 15, 1, -1)
        stroke[40, 40:138] = 1
        scan.boundary_report["seed"] = (25, 40)
        start = {"x": 40, "y": 40, "kind": "coverage_edge"}
        target = {"x": 137, "y": 40, "kind": "coverage_edge"}
        self.assertEqual(scan._forward_tip([start, target], stroke, (0, 0)), start)
        self.assertGreater(scan.boundary_report["trace_direction"]["cut"][0], start["x"])

    def test_direction_stays_on_original_side_when_return_end_also_moves(self):
        scan = example()
        image = np.zeros((110, 140), np.uint8)
        image[50, 25:81] = 1
        scan.boundary_report["seed"] = (51, 50)

        def end(x, y):
            return {"x": x, "y": y, "kind": "coverage_edge"}

        start, target = end(25, 50), end(80, 50)
        self.assertEqual(scan._forward_tip([target, start], image, (0, 0)), start)
        route = scan.boundary_report["trace_direction"].copy()
        # More of the return side is incidentally uncovered. The active end
        # loops close to the original return landmark on a separate arm.
        cv2.polylines(image, [np.array([(25, 50), (12, 50), (12, 85), (78, 85), (78, 55)])], False, 1)
        image[50, 80:122] = 1
        active, other = end(78, 55), end(121, 50)
        before = image.copy()
        self.assertEqual(scan._forward_tip([other, active], image, (0, 0)), active)
        np.testing.assert_array_equal(image, before)
        self.assertEqual(scan.boundary_report["trace_direction"], route)
        # A genuine three-way fork on the active arm has no unique continuation.
        image[68, 1:13] = 1
        self.assertIsNone(scan._forward_tip([active, other, end(1, 68)], image, (0, 0)))

    def test_all_short_side_tips_leave_no_navigation_target(self):
        scan = example()
        stroke = np.zeros((70, 90), np.uint8)
        stroke[36, 4:80] = 1
        stroke[31:36, 41] = 1
        stroke[36:43, 62] = 1
        near_forks = [{"x": 41, "y": 31, "kind": "gap_or_occlusion"}, {"x": 62, "y": 42, "kind": "gap_or_occlusion"}]
        forks = [{"x": 41, "y": 36}, {"x": 62, "y": 36}]
        self.assertEqual(scan._routing_ends(near_forks, forks, stroke, (0, 0)), [])
        self.assertIsNone(scan._forward_tip([], np.zeros((70, 90), np.uint8), (0, 0)))
        # A true endpoint of a different arm can approach within 5 px of the
        # junction without being connected by a short spur.
        stroke[50, 38:80] = 1
        stroke[42:51, 38] = 1
        near = {"x": 38, "y": 42, "kind": "gap_or_occlusion"}
        self.assertEqual(scan._routing_ends([near], forks, stroke, (0, 0)), [near])

    def test_only_forward_frontier_wins_over_a_verified_small_interior_twig(self):
        scan = example()
        stroke = np.zeros((140, 220), np.uint8)
        stroke[60, 30:181] = 1
        stroke[60:77, 75] = 1
        covered = np.ones_like(stroke, bool)
        scan.boundary_report["trace_direction"] = {"cut": (142, 60), "start": (110, 60), "return_end": (180, 60)}
        moving = {"x": 30, "y": 60, "kind": "coverage_edge"}
        fixed = {"x": 180, "y": 60, "kind": "coverage_edge"}
        twig = {"x": 75, "y": 76, "kind": "gap_or_occlusion"}
        ends = [fixed, twig, moving]
        self.assertEqual(scan._forward_tip(ends, stroke, (0, 0), covered), moving)
        twig["kind"] = "coverage_edge"
        self.assertIsNone(scan._forward_tip(ends, stroke, (0, 0), covered))
        twig["kind"] = "gap_or_occlusion"
        covered[61, 75] = False
        self.assertIsNone(scan._forward_tip(ends, stroke, (0, 0), covered))
        covered[:] = True
        stroke[76:106, 75] = 1
        twig["y"] = 105
        self.assertIsNone(scan._forward_tip(ends, stroke, (0, 0), covered))

    def _scan_with_hud(self):
        game = MapClient()
        mask = np.zeros((game.height, game.width), bool)
        mask[10:-10, 8:-8] = True
        mask[75:125, 122:190] = False
        scan = BoundaryScan(game, game.frame(), Viewport(0, 0, game.width, game.height),
                            mask_factory=lambda shape, frame: mask)
        scan.begin()
        scan._observe()
        return scan

    def test_hud_blocks_a_candidate_tip_and_its_required_surrounding_pixels(self):
        scan = self._scan_with_hud()
        source, right = (0, 0), (1, 0)
        attempted = {(source, direction) for direction in scan.directions if direction != right}
        stroke = np.zeros((41, 41), np.uint8)
        stroke[20, :21] = 1
        # Both tips are inside the right candidate's bounding box. The second
        # lands just outside the badge, but its support still touches the HUD.
        for local_x in (150, 194):
            x, y = scan.step_x + local_x, 100
            tip = {"x": x, "y": y, "kind": "coverage_edge"}
            self.assertIsNone(scan._next_tip_view([tip], stroke, (x-20, y-20), attempted, {}))

    def test_rim_stroke_returns_toward_center_then_advances_along_the_same_arm(self):
        scan = example()
        scan.begin()
        tipped = np.zeros(scan.mask.shape, np.uint8)
        tipped[15, 70:] = 1
        frame = scan.tile.copy()
        frame[tipped != 0] = (75, 99, 186)
        scan.views[(0, 0)] = scan._make_view(frame, scan.mask, (0, 0))
        point = (tipped.shape[1]-1, 15)
        tip = {"x": point[0], "y": point[1], "kind": "coverage_edge"}
        _, source, direction, _ = scan._next_tip_view([tip], tipped, (0, 0), set(), {})
        self.assertEqual((source, direction), ((0, 0), (0, -1)))
        # The tip is still at the right rim, but the same photographed stroke
        # is now vertically centered. Advance from this new view.
        shifted = scan.tile.copy()
        shifted[15+scan.step_y, 70:] = (75, 99, 186)
        scan.views[(0, -1)] = scan._make_view(shifted, scan.mask, (0, -scan.step_y))
        scan.links = {(0, 0): {(0, -1)}, (0, -1): {(0, 0)}}
        scan.grid_cell = (0, -1)
        _, source, direction, _ = scan._next_tip_view([tip], tipped, (0, 0), set(), {point: 1})
        self.assertEqual((source, direction), ((0, -1), (1, 0)))

    def test_tip_trail_follows_the_bend_without_using_the_adjacent_return_stroke(self):
        stroke = np.zeros((100, 160), np.uint8)
        cv2.polylines(stroke, [np.array([(4, 46), (120, 46), (120, 77), (54, 77), (54, 52)])], False, 1)
        trail = BoundaryScan._tip_trail(stroke, (300, 100), 354, 152)
        self.assertEqual(trail[:13], [(354, y) for y in range(152, 165)])
        self.assertIn((354, 177), trail)
        self.assertEqual(trail[-1], (393, 177))

    def test_fill_chooses_a_neighbor_that_reveals_the_missing_pixel(self):
        scan = self._scan_with_hud()
        covered = np.ones(scan.mask.shape, bool)
        inside = np.ones_like(covered)
        covered[100, scan.step_x + 150] = False
        # The right neighbor would leave this pixel under the badge. The
        # downward view reaches the same position in its unobstructed strip.
        def capture(cell, direction, attempted):
            self.assertEqual(direction, (0, 1))
            scan.views[direction] = scan._make_view(scan.tile, scan.mask, (0, scan.step_y))
            return direction
        with patch.object(scan, "_try_view", side_effect=capture) as move:
            scan._fill(inside, covered, (0, 0))
        move.assert_called_once()
        self.assertTrue(covered.all())

    def test_fill_uses_verified_route_around_a_gap_when_selecting_its_next_view(self):
        scan = example()
        scan.begin()
        path = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
        scan.links = {cell: set() for cell in path}
        for a, b in zip(path, path[1:]):
            scan.links[a].add(b)
            scan.links[b].add(a)
        h, w = scan.mask.shape
        # Both views uncover the same pixel. (1, 0) is adjacent in grid
        # coordinates, but getting there requires seven actual return steps.
        candidates = [((1, 0), (0, -1), 0, 0, w, h), ((0, 2), (-1, 0), 0, 0, w, h)]
        covered = scan.mask.copy()
        covered[50, 50] = False

        def capture(source, direction, attempted):
            self.assertEqual(source, (0, 2))
            target = (-1, 2)
            scan.views[target] = scan._make_view(scan.tile, scan.mask, (0, 0))
            return target

        with patch.object(scan, "_candidates", return_value=candidates), patch.object(scan, "_try_view", side_effect=capture):
            scan._fill(scan.mask, covered, (0, 0))
        self.assertTrue(covered.all())

    def test_boundary_first_then_fill_missing_interior(self):
        scan = example()
        messages = []
        scan.log = messages.append
        scan.run()
        report = scan.boundary_report
        self.assertTrue(scan.finished)
        self.assertEqual(report["status"], "closed")
        self.assertEqual(report["phase"], "complete")
        self.assertEqual(report["interior_unobserved_pixels"], 0)
        self.assertEqual(report["interior_unobserved_after_fill"], 0)
        self.assertTrue(any("已确认 10 格" in message for message in messages))
        self.assertGreater(len(report["boundary_cells"]), 8)
        self.assertTrue(report["fill_cells"])
        route = report["trace_direction"]
        self.assertGreater(abs(route["start"][1]-route["return_end"][1]), 140)
        # The first steps follow the top end. No planned view starts back at
        # the bottom end while the northern frontier continues to grow.
        self.assertTrue(all(row <= 0 for _, row in report["boundary_cells"][:6]))
        self.assertFalse(set(report["boundary_cells"]) & set(report["fill_cells"]))

    def test_persistent_gap_never_starts_fill(self):
        scan = example(gap=True)
        with self.assertRaisesRegex(ScanError, "开口|闭环"):
            scan.run()
        self.assertFalse(scan.finished)
        self.assertEqual(scan.boundary_report["phase"], "trace")
        self.assertGreaterEqual(len(scan.boundary_report["open_endpoints"]), 2)
        self.assertFalse(scan.boundary_report["fill_cells"])

    def test_search_for_missing_seed_is_bounded(self):
        scan = example(line=False)
        with self.assertRaisesRegex(ScanError, "两格"):
            scan.run()
        self.assertLessEqual(len(scan.views), 13)
        self.assertTrue(all(abs(x) + abs(y) <= 2 for x, y in scan.views))

    def test_unconnected_open_red_nearby_does_not_delay_seed_ring(self):
        scan = example()
        # This open stroke first appears alongside the far side of the ring.
        cv2.line(scan.game.world, (905, 370), (905, 650), (75, 99, 186), 3)
        observed_tips = []
        choose = scan._next_tip_view

        def check_tips(ends, component, origin, attempted, visits):
            observed_tips.extend((p["x"], p["y"]) for p in ends)
            return choose(ends, component, origin, attempted, visits)

        with patch.object(scan, "_next_tip_view", side_effect=check_tips):
            scan.run()
        report = scan.boundary_report
        self.assertEqual(report["status"], "closed")
        self.assertEqual(report["global_topology"]["status"], "mixed")
        self.assertTrue(report["global_topology"]["open_endpoints"])
        self.assertFalse(report["open_endpoints"])
        self.assertTrue(all(x + 165 < 905 for x, _ in observed_tips))
        self.assertEqual(report["closure_after_views"] + len(report["fill_cells"]), len(scan.views))
        self.assertEqual(report["interior_unobserved_after_fill"], 0)

    def _stationary_checkpoint(self, *, stroke_gap=False):
        scan = example()
        scan.begin()
        frame = scan.tile.copy()
        frame[:] = (52, 83, 72)
        cv2.rectangle(frame, (24, 20), (218, 166), (75, 99, 186), 3)
        visible = np.ones(frame.shape[:2], bool)
        visible[86:104, 115:129] = False
        if stroke_gap:
            visible[15:26, 140:152] = False
        first = scan._make_view(frame, visible, (0, 0))
        scan.views = {(0, 0): first}
        scan.resume_seed_cell = (0, 0)
        scan.boundary_report["seed"] = first.seed
        return scan, frame

    def test_closed_at_resume_goes_directly_to_only_unobserved_interior(self):
        scan, frame = self._stationary_checkpoint()
        phases = []

        def reveal(cell, direction, attempted):
            phases.append(scan.boundary_report["phase"])
            scan.views[(1, 0)] = scan._make_view(frame, np.ones(frame.shape[:2], bool), (0, 0))
            return (1, 0)

        with patch.object(scan, "_try_view", side_effect=reveal):
            scan.run()
        self.assertEqual(phases, ["fill"])
        self.assertEqual(scan.boundary_report["closure_after_views"], 1)
        self.assertEqual(scan.boundary_report["interior_unobserved_before_fill"], 18*14)
        self.assertEqual(scan.boundary_report["interior_unobserved_after_fill"], 0)

    def test_closed_contour_must_pass_the_fixed_return_landmark(self):
        scan, _ = self._stationary_checkpoint()
        scan.boundary_report["trace_direction"] = {"cut": (120, 20), "start": (75, 20), "return_end": (120, 90)}
        with self.assertRaisesRegex(ScanError, "return_end"):
            scan.run()
        self.assertFalse(scan.boundary_report["fill_cells"])

    def test_fresh_exposure_of_missing_stroke_ends_trace_on_that_same_view(self):
        scan, frame = self._stationary_checkpoint(stroke_gap=True)
        phases = []

        def reveal(cell, direction, attempted):
            phase = scan.boundary_report["phase"]
            phases.append(phase)
            self.assertLessEqual(len(phases), 2)
            valid = np.ones(frame.shape[:2], bool)
            if phase == "trace":
                valid[86:104, 115:129] = False
            new = (len(phases), 0)
            scan.views[new] = scan._make_view(frame, valid, (0, 0))
            return new

        with patch.object(scan, "_try_view", side_effect=reveal):
            scan.run()
        self.assertEqual(phases, ["trace", "fill"])
        self.assertEqual(scan.boundary_report["closure_after_views"], 2)
        self.assertEqual(scan.boundary_report["interior_unobserved_before_fill"], 18*14)
        self.assertEqual(scan.boundary_report["interior_unobserved_after_fill"], 0)

    def test_one_pixel_break_is_not_bridged_by_the_closure_gate(self):
        scan, frame = self._stationary_checkpoint()
        valid = np.ones(frame.shape[:2], bool)
        valid[16:25, 140] = False
        first = scan._make_view(frame, valid, (0, 0))
        scan.views[(0, 0)] = first
        scan.boundary_report["seed"] = first.seed
        with patch.object(scan, "_next_tip_view", return_value=None), self.assertRaisesRegex(ScanError, "开口"):
            scan.run()
        self.assertEqual(scan.boundary_report["status"], "open")
        self.assertFalse(scan.boundary_report["fill_cells"])
