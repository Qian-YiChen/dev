import unittest
from unittest.mock import patch

import numpy as np

from tests.test_world_map_scan import MapClient
from tools.world_map.scan import Viewport
from tools.world_map.stitch import RegistrationError
from tools.world_map.terrain_scan import TerrainScan


def scan_at(client):
    frame = client.frame()
    h, w = frame.shape[:2]
    return TerrainScan(client, frame, Viewport(0, 0, w, h), log=lambda _: None,
                       mask_factory=lambda shape, frame: np.ones(shape[:2], dtype=bool))


class TerrainScanTests(unittest.TestCase):
    def test_connected_navigation_returns_to_known_cell_through_neighbors(self):
        game = MapClient()
        start = game.x, game.y
        scan = scan_at(game)
        scan.begin()
        self.assertIsNone(scan.move_neighbor((1, 0)))
        self.assertIsNone(scan.move_neighbor((0, 1)))
        scan.go_to((0, 0))
        self.assertEqual(scan.grid_cell, (0, 0))
        self.assertEqual((game.x, game.y), start)
        with self.assertRaises(ValueError):
            scan.go_to((5, 7))

    def test_changed_camera_without_registration_is_not_recorded_as_a_neighbor(self):
        game = MapClient()
        scan = scan_at(game)
        scan.begin()
        with (patch.object(scan, "_measure", side_effect=RegistrationError("配准失败")),
              self.assertRaisesRegex(RegistrationError, "配准失败")):
            scan.move_neighbor((1, 0))
        self.assertEqual(scan.grid_cell, (0, 0))
        self.assertEqual(scan.links, {(0, 0): set()})
        (before, _), (after, _) = scan.failed_pair
        self.assertFalse(np.array_equal(before, after))
