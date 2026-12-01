import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.world_map.mask import boundary_content_mask
from tools.world_map.pan import PanDetectionError, detect_pan
from tools.world_map.scan import Viewport
from tools.world_map.stitch import estimate_offset_precise


class MapWindow:
    def __init__(self, gains, origin=(240, 160)):
        rng = np.random.default_rng(150)
        self.terrain = cv2.GaussianBlur(rng.integers(0, 256, (680, 960, 3), dtype=np.uint8), (5, 5), 0)
        self.position = np.array(origin, dtype=float)
        self.gains = gains
        self.gestures = []

    def frame(self):
        return cv2.getRectSubPix(self.terrain, (400, 280), tuple(np.add(self.position, (199.5, 139.5))))

    def drag(self, start, end, button):
        gain = self.gains.get(button, (0, 0))
        self.gestures.append((button, start, end))
        self.position = np.clip(self.position + (np.asarray(start) - end) * gain, (0, 0), (560, 400))


class PanTests(unittest.TestCase):
    def test_boundary_calibration_excludes_hud_cutouts_in_both_frames(self):
        game = MapWindow({"left": (1., 1.)})
        frame = game.frame()
        valid = boundary_content_mask(frame.shape)
        x, y, w, h = cv2.boundingRect(valid.astype(np.uint8))
        expected = valid[y:y+h, x:x+w]
        self.assertFalse(expected.all())
        with patch("tools.world_map.pan.estimate_offset_precise", wraps=estimate_offset_precise) as measure:
            detect_pan(game, frame, mask_factory=boundary_content_mask)
        self.assertTrue(measure.called)
        for measurement in measure.call_args_list:
            for key in ("before_mask", "after_mask"):
                np.testing.assert_array_equal(measurement.kwargs[key], expected)

    def test_left_calibration_restores_verified_origin_and_scales_scan_drag(self):
        game = MapWindow({"left": (1.25, 0.75)})
        original = game.frame()
        events = []
        cal = detect_pan(game, original, lambda label, frame: events.append(label))
        self.assertEqual(cal.button, "left")
        self.assertAlmostEqual(cal.x_gain, 1.25, delta=0.02)
        self.assertAlmostEqual(cal.y_gain, 0.75, delta=0.02)
        self.assertEqual(events[0], "pan-origin")
        np.testing.assert_array_equal(original, game.frame())
        cal.drag(game, Viewport(40, 36, 360, 225), 50, -24)
        np.testing.assert_allclose(game.position, (290, 136), atol=1)

    def test_stationary_left_uses_right(self):
        game = MapWindow({"right": (1., 1.)})
        cal = detect_pan(game, game.frame())
        self.assertEqual(cal.button, "right")
        self.assertEqual({b for b, _, _ in game.gestures}, {"left", "right"})
        np.testing.assert_array_equal(game.position, (240, 160))

    def test_reverse_mouse_is_supported_if_other_button_does_not_pan(self):
        game = MapWindow({"left": (-1., 1.)})
        cal = detect_pan(game, game.frame())
        self.assertEqual(cal.button, "left")
        self.assertAlmostEqual(cal.x_gain, -1., places=2)
        cal.drag(game, Viewport(40, 36, 360, 225), 32, 0)
        np.testing.assert_array_equal(game.position, (272, 160))

    def test_clipped_first_drag_is_restored_before_testing_opposite_direction(self):
        game = MapWindow({"left": (1., 1.)}, origin=(550, 399))
        original = game.frame()
        cal = detect_pan(game, original)
        self.assertEqual(cal.button, "left")
        np.testing.assert_array_equal(original, game.frame())

    def test_stationary_both_buttons_never_implies_a_successful_pan(self):
        game = MapWindow({})
        with self.assertRaises(PanDetectionError):
            detect_pan(game, game.frame())
        np.testing.assert_array_equal(game.position, (240, 160))
