import unittest

import numpy as np

from tools.world_map.mask import boundary_content_mask, map_content_mask


class MapMaskTest(unittest.TestCase):
    def test_boundary_covers_fixed_hud_and_tracking_rails(self):
        mask = boundary_content_mask((1080, 1920))
        # Include the translucent edges of the status badge, compass and cloud decoration.
        for box in (np.s_[132:202, 45:335], np.s_[820:1020, 65:185],
                    np.s_[858:1080, 1640:1920], np.s_[980:1040, 720:1200],
                    np.s_[560:865, 1790:1910]):
            self.assertFalse(mask[box].any())
        for x, y in ((100, 400), (1820, 216), (780, 100), (400, 979), (1208, 979)):
            self.assertFalse(mask[y-51:y+52, x-51:x+52].any())

    def test_boundary_retains_clean_terrain_next_to_controls_at_native_resolution(self):
        frame = np.full((1080, 1920, 3), (0, 0, 255), np.uint8)
        mask = boundary_content_mask(frame.shape, frame)
        for x, y in ((412, 180), (215, 410), (1710, 420), (1260, 890)):
            self.assertTrue(mask[y, x])
        self.assertGreater(mask.sum(), map_content_mask(frame.shape).sum())
        np.testing.assert_array_equal(mask, boundary_content_mask((1080, 1920)))
        np.testing.assert_array_equal(mask[::2, ::2], boundary_content_mask((540, 960)))

    def test_all_four_edge_bands_are_completely_excluded(self):
        mask = map_content_mask((1080, 1920))
        self.assertEqual(mask.dtype, np.bool_)
        expected = np.zeros_like(mask)
        expected[162:842, 250:1670] = True
        np.testing.assert_array_equal(mask, expected)

    def test_scales_with_client_resolution(self):
        base = map_content_mask((1080, 1920))
        np.testing.assert_array_equal(map_content_mask((540, 960, 3)), base[::2, ::2])

    def test_results_are_independent(self):
        first = map_content_mask((1080, 1920))
        first[:] = False
        self.assertTrue(map_content_mask((1080, 1920))[400, 400])

    def test_screen_edge_badges_are_masked_at_any_angle_or_color(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        for x, y in [(400, 979), (1208, 979), (780, 100), (100, 400), (1820, 215), (580, 500)]:
            frame[y - 51 : y + 52, x - 51 : x + 52] = (255, 90, 120)
        before = frame.copy()
        mask = map_content_mask(frame.shape, frame)
        self.assertTrue(mask[449:552, 529:632].all())
        self.assertEqual(mask[frame[:, :, 0] > 0].sum(), 103 * 103)
        np.testing.assert_array_equal(mask, map_content_mask(frame.shape))
        np.testing.assert_array_equal(frame, before)

    def test_bad_frame_shape_and_format_are_rejected(self):
        with self.assertRaises(ValueError):
            map_content_mask((0, 120))
        for frame in (
            np.zeros((90, 119, 3), np.uint8),
            np.zeros((90, 120, 4), np.uint8),
            np.zeros((90, 120), np.uint8),
            np.zeros((90, 120, 3), np.float32),
        ):
            with self.assertRaises(ValueError):
                map_content_mask((90, 120, 3), frame)
