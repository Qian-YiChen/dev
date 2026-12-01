import unittest

import numpy as np

from tools.world_map.mask import boundary_content_mask
from tools.world_map.repair_scan import repair_pixels
from tools.world_map.scan import ScanError, Viewport


class RepairClient:
    def __init__(self):
        self.height, self.width = 190, 280
        self.world = np.random.default_rng(93).integers(60, 210, (495, 770, 3), dtype=np.uint8)
        self.x, self.y = 23, 60
        self.pan = []
        self.block_original_start = False
        self.block_every_start = False

    def frame(self):
        tile = self.world[self.y:self.y+self.height, self.x:self.x+self.width].copy()
        tile[~boundary_content_mask(tile.shape)] = (1, 2, 245)
        return tile

    def drag(self, game, viewport, dx, dy, *, offset_x=0, offset_y=0):
        self.pan.append((dx, dy, offset_x, offset_y))
        if self.block_every_start or (self.block_original_start and offset_x == offset_y == 0):
            return
        self.x = min(self.world.shape[1]-self.width, max(0, self.x+dx))
        self.y = min(self.world.shape[0]-self.height, max(0, self.y+dy))

    def repair(self, target, max_moves=80):
        self.before = np.dstack((self.world, np.full(self.world.shape[:2], 255, np.uint8)))
        self.before[target, :3] = (60, 80, 80)
        return repair_pixels(self, self.frame(), Viewport(0, 0, self.width, self.height), self,
                             self.before, np.ones(target.shape, bool), target,
                             max_moves=max_moves, verify_frame=lambda _: None, log=lambda _: None)


class RepairScanTests(unittest.TestCase):
    def test_replaces_disjoint_regions_and_crosses_a_hole_wider_than_the_view(self):
        game = RepairClient()
        target = np.zeros(game.world.shape[:2], bool)
        target[120:301, 178:574] = True
        target[190:233, 265:311] = False
        target[355:387, 600:642] = True
        repaired, report = game.repair(target)
        np.testing.assert_array_equal(repaired[:, :, :3], game.world)
        np.testing.assert_array_equal(repaired[~target], game.before[~target])
        self.assertEqual(report["replaced_pixels"], int(target.sum()))
        self.assertGreater(report["moves"], 1)
        self.assertEqual(report["frames"], report["moves"]+1)
        self.assertEqual(report["remaining_pixels"], 0)

    def test_alternate_press_point_keeps_same_displacement(self):
        game = RepairClient()
        game.block_original_start = True
        target = np.zeros(game.world.shape[:2], bool)
        target[138:145, 332:346] = True
        repaired, report = game.repair(target)
        first, retry = game.pan[:2]
        self.assertEqual(first[:2], retry[:2])
        self.assertEqual(first[2:], (0, 0))
        self.assertNotEqual(retry[2:], (0, 0))
        np.testing.assert_array_equal(repaired[target, :3], game.world[target])
        self.assertEqual(report["remaining_pixels"], 0)

    def test_no_trusted_terrain_or_budget_does_not_return_old_pixels(self):
        game = RepairClient()
        target = np.ones(game.world.shape[:2], bool)
        with self.assertRaisesRegex(ScanError, "可信地形"):
            game.repair(target)
        self.assertFalse(game.pan)
        target[:] = False
        target[350:375, 501:592] = True
        with self.assertRaisesRegex(ScanError, "拖动上限"):
            game.repair(target, max_moves=0)
        self.assertFalse(game.pan)

    def test_blocked_camera_defers_direction_and_stops_without_publishing(self):
        game = RepairClient()
        game.block_every_start = True
        target = np.zeros(game.world.shape[:2], bool)
        target[148:165, 630:650] = True
        with self.assertRaisesRegex(ScanError, "机位|前进"):
            game.repair(target)
        self.assertLess(len(game.pan), 18)
        self.assertEqual(len({entry[2:] for entry in game.pan[:3]}), 3)
        self.assertNotEqual(game.pan[3][:2], game.pan[0][:2])
