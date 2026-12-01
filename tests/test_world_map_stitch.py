import unittest

import cv2
import numpy as np

from tools.world_map.stitch import (
    Mosaic,
    NoTerrainError,
    RegistrationError,
    _terrain_pixels,
    estimate_offset,
    estimate_offset_precise,
)


class OffsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        noise = np.random.default_rng(2601).integers(0, 256, (420, 600, 3), dtype=np.uint8)
        cls.terrain = cv2.GaussianBlur(noise, (5, 5), 0)

    def viewport(self, x=180, y=120):
        return self.terrain[y:y + 160, x:x + 240]

    def test_motion_in_all_four_directions_and_at_partial_edge(self):
        before = self.viewport()
        for expected, offset in [
            ((115, 0), (105, 0)), ((-120, 0), (-7, 0)), ((0, 66), (0, 83)),
            ((0, -72), (0, -63)), ((100, 0), (2, 1)), ((96, 60), (96, 60)),
            ((-100, 0), (0, 0)),
        ]:
            with self.subTest(offset=offset):
                after = self.viewport(180 + offset[0], 120 + offset[1])
                self.assertEqual(estimate_offset(before, after, expected), offset)

    def test_single_animated_overlay_does_not_set_offset(self):
        before = self.viewport().copy()
        after = self.viewport(285).copy()
        before[65:100, 100:138] = 255
        after[65:100, 100:138] = 255
        self.assertEqual(estimate_offset(before, after, (108, 0)), (105, 0))

    def test_asymmetric_decoration_masks_on_source_and_search_image(self):
        before = self.viewport().copy()
        after = self.viewport(285).copy()
        rng = np.random.default_rng(112)
        controls = rng.integers(0, 256, before.shape, dtype=np.uint8)
        old_mask = np.ones(before.shape[:2], dtype=bool)
        new_mask = np.ones_like(old_mask)
        old_mask[:69] = False
        old_mask[:, :37] = False
        new_mask[:69] = False
        new_mask[74:, 163:] = False
        before[~old_mask] = controls[~old_mask]
        after[~new_mask] = controls[~new_mask]
        self.assertEqual(estimate_offset(before, after, (110, 0), before_mask=old_mask,
                                         after_mask=new_mask), (105, 0))
        self.assertEqual(estimate_offset(after, before, (-110, 0), before_mask=new_mask,
                                         after_mask=old_mask), (-105, 0))

    def test_whole_neighbor_search_recovers_displacement_outside_command_band(self):
        before = self.viewport()
        after = self.viewport(310, 120)
        self.assertEqual(estimate_offset(before, after, (25, 0)), (130, 0))

    def test_only_textured_decoration_cannot_be_used_to_declare_a_boundary(self):
        before = np.full_like(self.viewport(), 76)
        before[:55] = self.viewport()[:55]
        mask = np.ones(before.shape[:2], dtype=np.uint8)
        mask[:55] = 0
        with self.assertRaises(RegistrationError):
            estimate_offset(before, before, (115, 0), before_mask=mask, after_mask=mask)

    def test_land_moves_independently_of_stationary_star_background(self):
        h, w = 250, 420
        rng = np.random.default_rng(992)
        sky = np.full((h, w, 3), (18, 21, 24), dtype=np.uint8)
        for _ in range(200):
            x, y = rng.integers((0, 0), (w, h))
            cv2.circle(sky, (int(x), int(y)), 2, (105, 145, 175), -1)
        cv2.ellipse(sky, (255, 80), (140, 70), 25, 0, 360, (75, 120, 160), 1)
        land = cv2.GaussianBlur(rng.integers(60, 210, (h, 600, 3), dtype=np.uint8), (3, 3), 0)
        yy, xx = np.indices(land.shape[:2])
        coast = xx < 125 + 0.45 * yy

        def frame(x):
            return np.where(coast[:, x:x + w, None], land[:, x:x + w], sky)

        self.assertEqual(estimate_offset(frame(0), frame(60), (62, 0)), (60, 0))
        self.assertEqual(estimate_offset(frame(60), frame(0), (-62, 0)), (-60, 0))
        with self.assertRaises(NoTerrainError):
            estimate_offset(sky, sky, (62, 0))

    def test_enclosed_dark_terrain_and_cool_water_are_retained(self):
        scene = np.full((220, 360, 3), (83, 126, 74), dtype=np.uint8)
        scene[:, :75] = (18, 21, 24)
        scene[50:173, 130:275] = (18, 21, 24)
        scene[:, 305:] = (36, 24, 19)
        mask, has_stars = _terrain_pixels(scene, None)
        self.assertTrue(has_stars)
        self.assertFalse(mask[100, 30])
        self.assertTrue(mask[110, 190])
        self.assertTrue(mask[110, 340])

    def test_masks_with_no_common_pixels_cannot_support_registration(self):
        frame = self.viewport()
        mask = np.ones(frame.shape[:2], dtype=bool)
        mask[80:] = False
        with self.assertRaises(RegistrationError):
            estimate_offset(frame, frame, (40, 0), before_mask=mask, after_mask=~mask)
        with self.assertRaisesRegex(ValueError, "蒙版"):
            estimate_offset(frame, frame, (40, 0), before_mask=mask[:80])

    def test_sparse_landmarks_between_fixed_grid_positions(self):
        terrain = np.full((400, 850, 3), (70, 60, 55), dtype=np.uint8)
        rng = np.random.default_rng(45)
        for x, y in [(321, 61), (394, 138), (455, 267), (501, 328), (571, 196)]:
            terrain[y:y + 15, x:x + 13] = rng.integers(0, 256, (15, 13, 3), dtype=np.uint8)
        self.assertEqual(estimate_offset(terrain[:, :600], terrain[:, 250:], (250, 0)), (250, 0))

    def test_fractional_camera_motion_does_not_round_each_drag(self):
        # Sample a moving camera, including pixels rendered between terrain pixels.
        step = 15.35
        previous = cv2.getRectSubPix(self.terrain, (240, 160), (160., 170.))
        position = 0.
        for n in range(1, 16):
            current = cv2.getRectSubPix(self.terrain, (240, 160), (160. + step * n, 170.))
            dx, dy = estimate_offset_precise(previous, current, (16, 0))
            self.assertLess(abs(dy), 0.15)
            position += dx
            previous = current
        self.assertAlmostEqual(position, step * 15, delta=0.5)

    def test_blank_periodic_and_unrelated_viewports_are_rejected(self):
        blank = np.zeros_like(self.viewport())
        repeating = np.tile(self.terrain[:16, :16], (10, 15, 1))
        for before, after in [
            (blank, blank), (repeating, np.roll(repeating, 3, axis=1)),
            (self.viewport(), self.viewport(350, 10)),
        ]:
            with self.subTest(), self.assertRaises(RegistrationError):
                estimate_offset(before, after, (115, 0))

    def test_identical_small_fixed_controls_cannot_hide_a_scene_change(self):
        rng = np.random.default_rng(417)
        before = rng.integers(0, 256, (160, 240, 3), dtype=np.uint8)
        after = rng.integers(0, 256, before.shape, dtype=np.uint8)
        after[:35] = before[:35]
        with self.assertRaises(RegistrationError):
            estimate_offset(before, after, (120, 0))


class MosaicTests(unittest.TestCase):
    def test_cross_row_reference_corrects_small_drift_and_rejects_large_error(self):
        rng = np.random.default_rng(410)
        terrain = cv2.GaussianBlur(rng.integers(0, 256, (390, 830, 3), dtype=np.uint8), (5, 5), 0)
        mosaic = Mosaic()
        for x, y in [(0, 0), (180, 0), (360, 0), (360, 100)]:
            mosaic.add(terrain[y:y + 250, x:x + 420], x, y)
        tile = terrain[100:350, 180:600]
        x, y = mosaic.align(tile, 182.5, 98.2)
        self.assertAlmostEqual(x, 180, delta=0.2)
        self.assertAlmostEqual(y, 100, delta=0.2)
        with self.assertRaises(RegistrationError):
            mosaic.align(tile, 189, 99)
        with self.assertRaises(RegistrationError):
            mosaic.align(tile, 214, 99)

        blank = np.zeros(tile.shape[:2], dtype=bool)
        self.assertEqual(mosaic.align(tile, 214, 99, mask=blank), (214, 99))
        self.assertEqual(mosaic.align(tile, 214, 99, neighbor_bounds=[]), (214, 99))
        self.assertEqual(mosaic.align(tile, 214, 99, neighbor_bounds=[(900, 900, 999, 999)]), (214, 99))
        verified = mosaic.align(tile, 182.5, 98.2, neighbor_bounds=[(0, 0, 420, 250)])
        self.assertAlmostEqual(verified[0], 180, delta=0.2)

    def test_cross_row_check_ignores_immediate_predecessor(self):
        rng = np.random.default_rng(33)
        tile = rng.integers(0, 256, (180, 250, 3), dtype=np.uint8)
        mosaic = Mosaic()
        mosaic.add(tile, 0, 0)
        self.assertEqual(mosaic.align(tile, 2.3, 1.2), (2.3, 1.2))

    def test_negative_coordinates_cross_blocks_and_roundtrip_png(self):
        rng = np.random.default_rng(25)
        reference = rng.integers(0, 256, (540, 760, 3), dtype=np.uint8)
        mosaic = Mosaic()
        for x, y in [(220, 200), (0, 0), (220, 0), (0, 200)]:
            mosaic.add(reference[y:y + 340, x:x + 540], x - 130, y - 80)
        actual, covered, origin = mosaic.render()
        self.assertEqual(origin, (-130, -80))
        self.assertTrue(covered.all())
        self.assertTrue(np.array_equal(reference, actual))
        ok, png = cv2.imencode(".png", actual)
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(reference, cv2.imdecode(png, cv2.IMREAD_COLOR)))

    def test_holes_are_explicit_and_overlap_preserves_first_pixels(self):
        mosaic = Mosaic()
        dark = np.zeros((12, 12, 3), dtype=np.uint8)
        light = np.full_like(dark, 200)
        mosaic.add(dark, 0, 0)
        mosaic.add(light, 8, 8)
        image, covered, _ = mosaic.render()
        self.assertFalse(covered[1, 16])
        self.assertTrue(covered[9, 9])
        np.testing.assert_array_equal(image[9, 9], [0, 0, 0])
        np.testing.assert_array_equal(image[18, 18], [200, 200, 200])

    def test_later_clear_pixels_fill_masked_holes_across_blocks(self):
        width = 530
        rng = np.random.default_rng(14)
        terrain = rng.integers(0, 256, (100, width + 12, 3), dtype=np.uint8)
        old_mask = np.ones((100, width), dtype=bool)
        old_mask[20:80, 510:] = False
        old_mask[:10, :10] = False
        before = terrain[:, :width].copy()
        before[~old_mask] = (255, 0, 255)
        mosaic = Mosaic()
        mosaic.add(before, 0, 0, mask=old_mask)
        without, covered, _ = mosaic.render()
        self.assertFalse(covered[50, 515])
        self.assertTrue((without[50, 515] == 0).all())
        new_mask = np.full((100, width), 255, dtype=np.uint8)
        mosaic.add(terrain[:, 12:], 12, 0, mask=new_mask)
        actual, covered, _ = mosaic.render()
        self.assertTrue(covered[50, 515])
        self.assertFalse(covered[0, 0])
        np.testing.assert_array_equal(actual[covered], terrain[covered])

    def test_canvas_limit_is_checked_before_growth(self):
        tile = np.zeros((10, 10, 3), dtype=np.uint8)
        mosaic = Mosaic(max_pixels=250)
        mosaic.add(tile, 0, 0)
        with self.assertRaises(ValueError):
            mosaic.add(tile, -10_000, 20)
        self.assertEqual(mosaic.render()[0].shape, tile.shape)
