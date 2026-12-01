import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from tools.world_map.stitch import RegistrationError
from tools.world_map.teleport import changed_icons, node_template_mask, teleport_action_text


class MapTeleportTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(985)
        texture = rng.integers(0, 160, size=(90, 160, 3), dtype=np.uint8)
        self.hidden = cv2.resize(texture, (640, 360), interpolation=cv2.INTER_CUBIC)
        self.visible = self.hidden.copy()
        self.mask = np.zeros(self.hidden.shape[:2], bool)
        self.mask[30:330, 40:600] = True

    @staticmethod
    def badge(image, point):
        cv2.circle(image, point, 10, (30, 70, 100), cv2.FILLED)
        cv2.circle(image, point, 9, (155, 249, 251), 2)
        cv2.drawMarker(image, point, (253, 254, 249), cv2.MARKER_DIAMOND, 10, 2)

    def test_three_frame_cycle_finds_restored_icon_in_visible_coordinates(self):
        self.badge(self.visible, (222, 141))
        self.badge(self.visible, (18, 128))
        shifted = cv2.warpAffine(self.hidden, np.float32([[1, 0, -2], [0, 1, 1]]), (640, 360))
        restored = cv2.warpAffine(self.visible, np.float32([[1, 0, 1], [0, 1, -2]]), (640, 360))
        boxes = changed_icons(self.visible, shifted, self.mask, restored=restored)
        self.assertEqual(len(boxes), 1)
        x, y, w, h = boxes[0]
        self.assertTrue(x < 222 < x + w and y < 141 < y + h)
        self.assertLess(w, 28)

    def test_missing_restoration_rejects_transient_icon(self):
        self.badge(self.visible, (222, 141))
        self.assertTrue(changed_icons(self.visible, self.hidden, self.mask))
        self.assertEqual(changed_icons(self.visible, self.hidden, self.mask, restored=self.hidden.copy()), [])

    def test_transparent_template_keeps_badge_and_excludes_surrounding_terrain(self):
        self.badge(self.visible, (222, 141))
        alpha = node_template_mask(self.visible, self.hidden, (208, 127, 29, 29))
        self.assertEqual(alpha.shape, (29, 29))
        self.assertEqual(alpha[14, 14], 255)
        self.assertEqual(alpha[0, 0], 0)

    def test_soft_fog_or_camera_change_is_not_an_icon(self):
        yy, xx = np.ogrid[:360, :640]
        fog = 70 * np.exp(-((xx - 220) ** 2 + (yy - 140) ** 2) / 55)
        foggy = np.clip(self.hidden.astype(np.float32) + fog[:, :, None], 0, 255).astype(np.uint8)
        self.assertEqual(changed_icons(foggy, self.hidden, self.mask, restored=foggy.copy()), [])
        moved = cv2.warpAffine(self.hidden, np.float32([[1, 0, 12], [0, 1, 0]]), (640, 360))
        with self.assertRaises(RegistrationError):
            changed_icons(self.visible, moved, self.mask)

    def ocr(self, lines):
        engine = Mock()
        engine.ocr.return_value = [
            [([(10, y), (30, y), (30, y + 6), (10, y + 6)], (label, confidence)) for y, label, confidence in lines]
        ]
        with patch("tools.world_map.teleport._ocr_engine", return_value=engine):
            result = teleport_action_text(self.visible)
        cropped = engine.ocr.call_args.args[0]
        self.assertLess(cropped.shape[1], self.visible.shape[1] * 0.4)
        return result

    def test_actual_action_or_lock_message_is_returned_verbatim(self):
        self.assertEqual(self.ocr([(304, "快速传送", 0.98)]), "快速传送")
        rows = [(40, "星脉节点", 0.99), (150, "尚未解锁此节点", 0.96), (320, "传送", 0.98)]
        self.assertEqual(self.ocr(rows), "尚未解锁此节点")

    def test_description_or_low_confidence_ocr_does_not_confirm_action(self):
        self.assertEqual(self.ocr([(160, "点击传送", 0.99), (250, "可传送至此区域。", 0.98), (300, "传送", 0.30)]), "")
