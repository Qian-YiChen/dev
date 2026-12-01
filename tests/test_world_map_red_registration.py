import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.world_map.pan import PanCalibration
from tools.world_map.red_registration import estimate_red_offset
from tools.world_map.scan import MapScan, Viewport
from tools.world_map.stitch import NoTerrainError, RegistrationError
from tools.world_map.terrain_scan import TerrainScan


class RedRegistrationTests(unittest.TestCase):
    def setUp(self):
        self.h, self.w = 400, 680
        self.sky = np.full((self.h, self.w, 3), (18, 21, 24), np.uint8)
        rng = np.random.default_rng(757)
        for _ in range(200):
            x, y = rng.integers((0, 0), (self.w, self.h))
            cv2.circle(self.sky, (int(x), int(y)), 1, (105, 150, 195), -1)
        cv2.ellipse(self.sky, (420, 160), (195, 75), 12, 0, 360, (76, 110, 137), 1)
        self.red = np.zeros((650, 1300), np.uint8)
        xx = np.arange(self.red.shape[1])
        yy = (190 + 0.00075 * (xx-510)**2 + 45*np.sin(xx/140)).astype(int)
        cv2.polylines(self.red, [np.column_stack((xx, yy)).astype(np.int32)], False, 1, 3)

    def frame(self, x=140, y=80):
        view = self.sky.copy()
        view[self.red[y:y+self.h, x:x+self.w] != 0] = (38, 47, 130)
        return view

    def test_curved_map_ridge_moves_while_star_points_stay_fixed(self):
        before = self.frame()
        for dx, dy in ((109, 0), (-70, 0), (0, 87), (0, -38)):
            with self.subTest(dx=dx, dy=dy):
                after = self.frame(140+dx, 80+dy)
                self.assertEqual(estimate_red_offset(before, after, (dx, dy)), (dx, dy))
        self.assertEqual(estimate_red_offset(before, before, (0, 0)), (0, 0))

    def test_no_red_and_arbitrarily_long_straight_line_are_unusable(self):
        with self.assertRaises(RegistrationError):
            estimate_red_offset(self.sky, self.sky, (100, 0))
        self.red.fill(0)
        cv2.line(self.red, (0, 120), (1200, 330), 1, 3)
        with self.assertRaises(RegistrationError):
            estimate_red_offset(self.frame(), self.frame(235, 80), (95, 0))

    def test_repeated_bends_have_no_unique_translation(self):
        self.red.fill(0)
        xx = np.arange(self.red.shape[1])
        yy = (230 + 45*np.sin(2*np.pi*xx/96)).round().astype(int)
        cv2.polylines(self.red, [np.column_stack((xx, yy)).astype(np.int32)], False, 1, 3)
        with self.assertRaises(RegistrationError):
            estimate_red_offset(self.frame(), self.frame(240, 80), (150, 0))

    def test_long_shallow_bend_can_verify_forward_inverse_and_return_on_fixed_stars(self):
        sky = np.tile(self.sky, (2, 1, 1))[:720].copy()
        points = np.int32([(190, 110), (194, 210), (209, 320), (218, 475), (219, 580)])

        def view(camera_y):
            image = sky.copy()
            cv2.polylines(image, [points - (0, camera_y)], False, (38, 47, 130), 3)
            return image

        before, after = view(0), view(-90)
        self.assertEqual(estimate_red_offset(before, after, (0, -90)), (0, -90))
        self.assertEqual(estimate_red_offset(after, before, (0, 90)), (0, 90))
        self.assertEqual(estimate_red_offset(before, view(0), (0, 0)), (0, 0))
        # Removing the bend leaves hundreds of real red pixels. A perfect
        # alignment of that straight diagonal still cannot establish a pose.
        points = np.int32([(190, 110), (219, 580)])
        with self.assertRaises(RegistrationError):
            estimate_red_offset(view(0), view(-90), (0, -90))

    def camera_scan(self):
        class Camera:
            def __init__(self, render):
                self.x, self.y = 140, 80
                self.render = render

            def frame(self):
                return self.render(self.x, self.y)

            def drag(self, a, b, button):
                self.x += a[0]-b[0]
                self.y += a[1]-b[1]

        camera = Camera(self.frame)
        scan = TerrainScan(camera, camera.frame(), Viewport(0, 0, self.w, self.h),
                           mask_factory=lambda shape, frame: np.ones(shape[:2], bool), log=lambda _: None)
        return camera, scan

    def test_red_pose_requires_calibration_and_can_verify_return(self):
        camera, scan = self.camera_scan()
        current = camera.frame()
        with patch.object(MapScan, "_measure", side_effect=NoTerrainError("外侧无地形")):
            with self.assertRaises(NoTerrainError):
                scan._measure(current, current, (0, 0), before_mask=scan.mask, after_mask=scan.mask)
            scan.pan = PanCalibration("left", 1, 1)
            # The starting ridge was independently verified. A plain star view
            # cannot enter this path and become new map evidence.
            scan._red_certified_frame = scan.tile
            scan.begin()
            scan.step_x = 105
            self.assertIsNone(scan.move_neighbor((1, 0)))
            scan.go_to((0, 0))
            self.assertEqual((camera.x, camera.y), (140, 80))

    def test_lost_bend_leaves_last_confirmed_cell_until_new_pose_is_verified(self):
        camera, scan = self.camera_scan()
        scan.pan = PanCalibration("left", 1, 1)
        scan._red_certified_frame = scan.tile
        scan.begin()
        scan.step_x = 104
        with (patch.object(MapScan, "_measure", side_effect=NoTerrainError("外侧无地形")),
              patch("tools.world_map.red_registration.estimate_red_offset", side_effect=RegistrationError("仅有直线")),
              self.assertRaisesRegex(NoTerrainError, "仅有直线")):
            scan.move_neighbor((1, 0))
        self.assertEqual(scan.moves, 1)
        self.assertEqual((camera.x, camera.y), (244, 80))
        self.assertEqual(scan.grid_cell, (0, 0))
        self.assertEqual(scan.positions, [(0, 0)])
