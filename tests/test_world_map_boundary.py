import unittest

import cv2
import numpy as np

from tools.world_map.boundary import analyze_boundary, red_line_mask


class RedBoundaryTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((360, 540, 3), (105, 153, 112), np.uint8)
        self.red = (75, 99, 186)  # Native game-map line sampled from green terrain.
        self.coverage = np.ones(self.image.shape[:2], bool)

    def test_realistic_red_curve_and_gold_outline(self):
        cv2.ellipse(self.image, (250, 170), (95, 72), 0, 0, 360, self.red, 3)
        cv2.line(self.image, (200, 15), (450, 15), (73, 183, 239), 4)
        cv2.circle(self.image, (90, 85), 9, self.red, 2)
        result = analyze_boundary(self.image, self.coverage)
        self.assertEqual(result["status"], "closed")
        self.assertEqual(len(result["closed_polygons"]), 1)
        self.assertTrue(result["interior_mask"][170, 250])
        self.assertFalse(result["boundary_mask"][15, 250])
        self.assertFalse(result["boundary_mask"][85, 99])
        self.assertFalse(result["boundary_mask"][170, 250])
        self.assertFalse(red_line_mask(self.image)[85, 99])

    def test_literal_gap_yields_endpoints_without_filling(self):
        ring = np.zeros(self.image.shape[:2], np.uint8)
        cv2.rectangle(ring, (55, 75), (455, 260), 1, 2)
        ring[65:85, 233:243] = 0
        result = analyze_boundary(None, self.coverage, line_mask=ring)
        self.assertEqual(result["status"], "open")
        self.assertEqual([end["kind"] for end in result["open_endpoints"]], ["gap_or_occlusion"] * 2)
        self.assertFalse(result["interior_mask"].any())

    def test_short_warm_crossing_requires_observed_pixels_on_the_same_stroke(self):
        cv2.rectangle(self.image, (55, 90), (440, 270), self.red, 2)
        # Hue 15 is outside the strong red gate, as on a gold line in the game.
        self.image[89:92, 249:252] = (144, 197, 255)
        self.assertTrue(red_line_mask(self.image)[90, 250])
        self.assertEqual(analyze_boundary(self.image)["status"], "closed")
        self.image[85:96, 250] = (105, 153, 112)
        self.assertFalse(red_line_mask(self.image)[90, 250])
        self.assertEqual(analyze_boundary(self.image)["status"], "open")

    def test_red_path_crosses_a_tinted_yellow_road_without_following_it(self):
        for hue in (12, 13):
            with self.subTest(hue=hue):
                image = self.image.copy()
                tinted_road = cv2.cvtColor(np.uint8([[[hue, 150, 195]]]), cv2.COLOR_HSV2BGR)[0, 0]
                cv2.line(image, (70, 150), (450, 150), self.red, 2)
                image[75:235, 249:252] = tinted_road
                mask = red_line_mask(image)
                self.assertTrue(mask[150, 80:445].all())
                self.assertFalse(mask[75:146, 249:252].any())
                self.assertFalse(mask[155:235, 249:252].any())
                image[145:155, :] = (105, 153, 112)
                self.assertFalse(red_line_mask(image).any())

    def test_weak_colour_does_not_extend_one_sided_strokes_or_cross_coverage_gaps(self):
        cv2.line(self.image, (80, 150), (245, 150), self.red, 2)
        self.image[149:152, 245:249] = (144, 197, 255)
        self.assertFalse(red_line_mask(self.image)[150, 247])
        cv2.line(self.image, (249, 150), (420, 150), self.red, 2)
        self.coverage[145:156, 246:248] = False
        self.assertFalse(red_line_mask(self.image, self.coverage)[150, 247])

    def test_only_tiny_spurs_on_a_native_closed_loop_are_tolerated(self):
        ring = np.zeros(self.coverage.shape, dtype=np.uint8)
        cv2.rectangle(ring, (60, 90), (440, 270), 1, 2)
        cv2.line(ring, (240, 90), (240, 84), 1, 1)
        result = analyze_boundary(None, self.coverage, line_mask=ring)
        self.assertEqual(result["status"], "closed")
        self.assertTrue(result["short_spurs"])
        self.assertTrue(all(spur["length_pixels"] <= 8 for spur in result["short_spurs"]))
        ring[85:96, 320:325] = 0
        self.assertEqual(analyze_boundary(None, self.coverage, line_mask=ring)["status"], "open")
        cv2.line(ring, (310, 90), (335, 90), 1, 2)
        cv2.line(ring, (240, 90), (240, 60), 1, 1)
        long_branch = analyze_boundary(None, self.coverage, line_mask=ring)
        self.assertEqual(long_branch["status"], "open")
        self.assertTrue(long_branch["junctions"])

    def test_branch_disqualifies_a_region_partition(self):
        ring = np.zeros(self.image.shape[:2], np.uint8)
        cv2.rectangle(ring, (55, 75), (455, 260), 1, 2)
        cv2.line(ring, (230, 75), (230, 260), 1, 2)
        result = analyze_boundary(None, self.coverage, line_mask=ring)
        self.assertGreaterEqual(len(result["junctions"]), 2)
        self.assertFalse(result["closed_polygons"])

    def test_thicker_ink_at_a_turn_does_not_split_the_existing_cycle(self):
        ring = np.zeros_like(self.coverage, np.uint8)
        cv2.rectangle(ring, (60, 90), (440, 270), 1, 2)
        # The twig runs eight steps to the centreline and thirteen to the
        # ribbon's inside contour, as observed on the west side of the live map.
        for x in range(220, 261):
            radius = min(5, 1 + (x-220)//2, 1 + (260-x)//2)
            ring[90-radius:91+radius, x] = 1
        cv2.line(ring, (240, 85), (240, 82), 1)
        result = analyze_boundary(None, self.coverage, line_mask=ring)
        self.assertEqual(result["status"], "closed")
        self.assertEqual([p["length_pixels"] for p in result["short_spurs"]], [8])
        self.assertTrue(result["interior_mask"][150, 240])

    def test_native_folded_twig_is_tolerated_only_on_an_observed_cycle(self):
        ring = np.zeros_like(self.coverage, np.uint8)
        cv2.rectangle(ring, (191, 90), (420, 260), 1)
        # Native skeleton from the 62-view survey, translated to the left side
        # of this test ring. The photographed 16-step path spans 11 by 9.
        offsets = [(0, 0), (1, -1), (2, 0), (2, 1), (3, 2), (4, 2), (4, 3),
                   (5, 4), (6, 4), (6, 5), (7, 5), (7, 6), (8, 6), (8, 7),
                   (9, 7), (10, 8), (11, 8)]
        for x, y in offsets:
            ring[150+y, 180+x] = 1
        result = analyze_boundary(None, self.coverage, line_mask=ring)
        self.assertEqual(result["status"], "closed")
        self.assertEqual([p["length_pixels"] for p in result["short_spurs"]], [16])
        ring[90, 310] = 0
        result = analyze_boundary(None, self.coverage, line_mask=ring)
        self.assertEqual(result["status"], "open")
        self.assertFalse(result["short_spurs"])

    def test_straight_sixteen_pixel_side_path_is_left_unresolved(self):
        ring = np.zeros_like(self.coverage, np.uint8)
        cv2.rectangle(ring, (60, 90), (440, 270), 1)
        cv2.line(ring, (240, 90), (240, 74), 1)
        self.assertEqual(analyze_boundary(None, self.coverage, line_mask=ring)["status"], "open")

    def test_two_short_twigs_must_have_a_short_stem_to_the_cycle(self):
        for stem, expected in ((5, "closed"), (32, "open")):
            with self.subTest(stem=stem):
                ring = np.zeros_like(self.coverage, np.uint8)
                cv2.rectangle(ring, (60, 90), (440, 270), 1, 2)
                cv2.line(ring, (240, 90), (240, 90-stem), 1)
                cv2.line(ring, (237, 90-stem), (243, 90-stem), 1)
                result = analyze_boundary(None, self.coverage, line_mask=ring)
                self.assertEqual(result["status"], expected)

    def test_a_short_twig_cannot_hide_a_second_small_cycle(self):
        ring = np.zeros_like(self.coverage, np.uint8)
        cv2.rectangle(ring, (60, 90), (440, 270), 1, 2)
        cv2.rectangle(ring, (165, 72), (190, 90), 1, 1)
        cv2.line(ring, (240, 90), (240, 84), 1)
        result = analyze_boundary(None, self.coverage, line_mask=ring)
        self.assertEqual(result["status"], "open")
        self.assertFalse(result["closed_polygons"])

    def test_coverage_cut_and_canvas_edge_identify_open_ends(self):
        cv2.line(self.image, (0, 160), (539, 160), self.red, 3)
        self.coverage[:, 335:] = False
        result = analyze_boundary(self.image, self.coverage)
        self.assertEqual({p["kind"] for p in result["open_endpoints"]}, {"image_edge", "coverage_edge"})

    def test_closed_path_can_plan_missing_interior_but_not_if_outline_is_unseen(self):
        ring = np.zeros(self.image.shape[:2], np.uint8)
        cv2.rectangle(ring, (55, 75), (455, 260), 1, 2)
        self.coverage[140:160, 200:242] = False
        strict = analyze_boundary(None, self.coverage, line_mask=ring)
        self.assertFalse(strict["closed_polygons"])
        plan = analyze_boundary(None, self.coverage, line_mask=ring, require_interior_coverage=False)
        self.assertTrue(plan["interior_mask"][150, 210])
        poly = plan["closed_polygons"][0]
        self.assertEqual(poly["area_pixels"] - poly["covered_interior_pixels"], 20 * 42)
        self.coverage[73, 85] = False  # The photographed ring lacks a full clear exterior margin.
        result = analyze_boundary(None, self.coverage, line_mask=ring, require_interior_coverage=False)
        self.assertFalse(result["closed_polygons"])

    def test_nested_loops_are_recorded_without_assigning_world_semantics(self):
        ring = np.zeros(self.image.shape[:2], np.uint8)
        cv2.rectangle(ring, (55, 52), (470, 300), 1, 2)
        cv2.circle(ring, (260, 152), 49, 1, 2)
        result = analyze_boundary(None, self.coverage, line_mask=ring)
        self.assertEqual(sorted(p["position"] for p in result["closed_polygons"]), ["nested", "outermost_observed"])

    def test_alpha_is_respected_for_input_and_interior(self):
        cv2.rectangle(self.image, (55, 75), (455, 260), self.red, 2)
        image = cv2.cvtColor(self.image, cv2.COLOR_BGR2BGRA)
        image[140:165, 180:200, 3] = 0
        self.assertFalse(analyze_boundary(image, self.coverage)["closed_polygons"])
        image[:, :, 3] = 0
        self.assertFalse(red_line_mask(image).any())
