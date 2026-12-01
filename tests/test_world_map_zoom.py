import unittest

import cv2
import numpy as np

from tools.world_map.zoom import require_maximum, zoom_fraction


def _slider(position, *, white=False, decoy=None):
    frame = np.full((1080, 1920, 3), 240 if white else 95, np.uint8)
    cv2.line(frame, (786, 1008), (1130, 1008), (222, 226, 232), 6)
    cv2.line(frame, (786, 1008), (1130, 1008), (58, 60, 66), 3)
    if decoy is not None:
        # A light vertical stroke over the rail wins a vertical-only contrast test.
        cv2.rectangle(frame, (decoy - 5, 991), (decoy + 5, 1025), (43, 42, 39), cv2.FILLED)
        cv2.line(frame, (decoy, 993), (decoy, 1023), (255, 255, 255), 2)
    if position is None:
        return frame
    origin = np.array((position, 1008))

    def fill(color, points):
        cv2.fillPoly(frame, [np.asarray(points) + origin], (color,) * 3)

    fill(
        65,
        [
            (0, -16),
            (5, -7),
            (8, -4),
            (17, -1),
            (8, 4),
            (4, 8),
            (0, 16),
            (-4, 8),
            (-8, 4),
            (-17, -1),
            (-8, -4),
            (-5, -7),
        ],
    )
    fill(244, [(0, -13), (0, 0), (-14, -1), (-4, -3), (-2, -5)])
    fill(212, [(0, -13), (2, -5), (4, -3), (14, -1), (0, 0)])
    fill(212, [(-14, 0), (0, 0), (0, 13), (-2, 5), (-4, 2)])
    fill(167, [(0, 0), (14, 0), (4, 2), (2, 5), (0, 13)])
    cv2.line(frame, (position, 1000), (position, 1006), (233,) * 3, 1)
    cv2.line(frame, (position, 1010), (position, 1017), (198,) * 3, 1)
    return frame


class ZoomSliderTest(unittest.TestCase):
    def test_text_on_rail_does_not_hide_maximum(self):
        for white in (False, True):
            with self.subTest(white=white):
                self.assertGreaterEqual(require_maximum(_slider(1126, white=white, decoy=1007)), 0.985)

    def test_true_middle_position_with_text_at_the_end_stays_below_maximum(self):
        frame = _slider(1008, decoy=1126)
        self.assertAlmostEqual(zoom_fraction(frame), 0.645, delta=0.01)
        with self.assertRaisesRegex(RuntimeError, "实测位置"):
            require_maximum(frame)

    def test_no_handle_or_two_indistinguishable_handles_is_ambiguous(self):
        self.assertIsNone(zoom_fraction(_slider(None, decoy=1126)))
        frame = _slider(1008)
        frame[988:1027, 1106:1145] = _slider(1126)[988:1027, 1106:1145]
        self.assertIsNone(zoom_fraction(frame))

    def test_proportional_client_sizes(self):
        frame = _slider(1126, decoy=1007)
        for size in ((1280, 720), (2560, 1440)):
            with self.subTest(size=size):
                self.assertGreaterEqual(require_maximum(cv2.resize(frame, size)), 0.985)
