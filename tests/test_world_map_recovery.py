import unittest
from unittest.mock import patch

import numpy as np

from tests.test_world_map_scan import MapClient
from tools.world_map.boundary_scan import BoundaryScan
from tools.world_map.recovery import relocalize
from tools.world_map.scan import ScanError, Viewport


def build(game):
    frame = game.frame()
    h, w = frame.shape[:2]
    return BoundaryScan(game, frame, Viewport(0, 0, w, h), verify_frame=lambda _: None,
                        mask_factory=lambda shape, frame: np.ones(shape[:2], bool), log=lambda _: None)


class RegistrationRecoveryTests(unittest.TestCase):
    def test_fresh_image_rejoins_a_neighbor_using_its_pixels_without_replacing_the_mosaic(self):
        game = MapClient()
        original = game.x, game.y
        scan = build(game)
        scan.begin()
        self.assertIsNone(scan.move_neighbor((1, 0)))
        scan.go_to((0, 0))
        before = scan.mosaic.render()[0]
        data = dict(scan.grid_bounds)
        neighbor_x, neighbor_y = scan.grid_bounds[(1, 0)][:2]
        game.x, game.y = original[0]+neighbor_x+7, original[1]+neighbor_y+5
        report = relocalize(scan)
        self.assertEqual(report["rejoined_cell"], [1, 0])
        np.testing.assert_allclose(report["measured_origin"], (neighbor_x+7, neighbor_y+5), atol=0.65)
        self.assertGreaterEqual(report["independent_matching_patches"], 3)
        self.assertEqual(scan.grid_cell, (1, 0))
        self.assertEqual((game.x, game.y), (original[0]+neighbor_x, original[1]+neighbor_y))
        self.assertEqual(scan.grid_bounds, data)
        np.testing.assert_array_equal(scan.mosaic.render()[0], before)

    def test_featureless_current_frame_does_not_move_or_mutate_last_confirmed_pose(self):
        game = MapClient()
        scan = build(game)
        scan.begin()
        previous = (scan.x, scan.y, scan.grid_cell, scan.tile)
        with (patch.object(game, "frame", return_value=np.full_like(scan.tile, 48)),
              patch.object(game, "drag") as drag, self.assertRaises(ScanError)):
            relocalize(scan)
        drag.assert_not_called()
        self.assertEqual((scan.x, scan.y, scan.grid_cell), previous[:3])
        self.assertIs(scan.tile, previous[3])
        self.assertEqual(set(scan.grid_bounds), {(0, 0)})

    def test_transient_overlay_can_clear_on_a_second_passive_frame(self):
        game = MapClient()
        scan = build(game)
        scan.begin()
        frames = [np.full_like(scan.tile, 48), game.frame()]
        with patch.object(game, "frame", side_effect=frames), patch.object(game, "drag") as drag:
            report = relocalize(scan)
        self.assertEqual(report["fresh_frames"], 2)
        self.assertEqual(report["rejoined_cell"], [0, 0])
        drag.assert_not_called()
