import unittest

import numpy as np

from tools.world_map.offline import check_masked_replay, check_reconstruction, compare_frames


class WorldMapOfflineTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1701)
        self.terrain = rng.integers(20, 180, (432, 768, 3), dtype=np.uint8)

    def test_six_crops_reconstruct_native_pixels_in_both_directions(self):
        image, report = check_reconstruction(self.terrain)
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["tile_origins"]), 6)
        self.assertEqual(report["different_pixels"], 0)
        np.testing.assert_array_equal(image, self.terrain)

    def test_fixed_hud_is_filled_only_from_observed_source_pixels(self):
        decorations = np.full_like(self.terrain, (235, 0, 228))
        image, report = check_masked_replay(self.terrain, decorations)
        self.assertTrue(report["passed"], report)
        self.assertGreater(report["previously_hidden_pixels_revealed_by_second_frame"], 0)
        self.assertGreater(report["unobserved_transparent_pixels"], 0)
        self.assertEqual(image.shape[2], 4)
        visible = image[:, :, 3] == 255
        h, w = image.shape[:2]
        np.testing.assert_array_equal(image[:, :, :3][visible], self.terrain[:h, :w][visible])
        self.assertEqual(int(np.count_nonzero(~visible)), report["unobserved_transparent_pixels"])

    def test_independent_frame_check_excludes_an_open_filter_panel(self):
        with_panel = self.terrain.copy()
        with_panel[:, 550:] = (255, 240, 232)
        report = compare_frames(with_panel, self.terrain)
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["offset"], [0, 0])
        self.assertEqual(report["mean_channel_difference_0_to_255"], 0)
        self.assertGreater(report["compared_pixels"], 0)
