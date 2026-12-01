import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tools.world_map.legend import is_adventure_map, read_legend
from tools.world_map.markers import annotate_map, save_example


class WorldMapMarkerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.catalog = Path(temp.name)
        rng = np.random.default_rng(42)
        self.image = rng.integers(0, 120, (140, 1160, 3), dtype=np.uint8)
        self.icon = rng.integers(100, 255, (18, 22, 3), dtype=np.uint8)
        for x, y in [(80, 30), (1018, 58), (1088, 58)]:
            self.image[y:y + 18, x:x + 22] = self.icon

    def test_unconfigured_preserves_original_image(self):
        annotated, report = annotate_map(self.image, self.catalog)
        np.testing.assert_array_equal(self.image, annotated)
        self.assertEqual(report["status"], "unconfigured")
        self.assertEqual(report["points"], [])

    def test_native_coordinates_across_block_seams_and_exemplar_deduplication(self):
        source = self.image.copy()
        template = save_example(source, self.catalog, "teleport", "传送点", (80, 30, 22, 18))
        # Different filename represents a second sample of the same icon.
        (template.parent / "variant.png").write_bytes(template.read_bytes())
        annotated, report = annotate_map(source, self.catalog)
        self.assertEqual(report["categories"], {"teleport": "传送点"})
        self.assertEqual([(p["x"], p["y"]) for p in report["points"]], [(91, 39), (1029, 67), (1099, 67)])
        self.assertEqual(report["points"][0]["id"], "teleport-1")
        self.assertFalse(np.array_equal(annotated, source))
        np.testing.assert_array_equal(source, self.image)

    def test_conflicting_categories_are_reported_without_guessing(self):
        path = save_example(self.image, self.catalog, "a", "类别 A", (80, 30, 22, 18))
        other = self.catalog / "b"
        other.mkdir()
        (other / path.name).write_bytes(path.read_bytes())
        _, report = annotate_map(self.image, self.catalog)
        self.assertEqual(len(report["ambiguous"]), 3)
        self.assertEqual(report["points"], [])
        self.assertEqual(report["status"], "no_matches")

    def test_registered_type_without_matches_is_distinct_from_an_empty_catalogue(self):
        save_example(self.image, self.catalog, "teleport", "传送点", (80, 30, 22, 18))
        blank = np.full((100, 200, 3), 90, np.uint8)
        annotated, report = annotate_map(blank, self.catalog)
        self.assertEqual(report["status"], "no_matches")
        self.assertEqual(report["ambiguous"], [])
        np.testing.assert_array_equal(annotated, blank)

    def test_icon_boxes_require_full_coverage(self):
        save_example(self.image, self.catalog, "teleport", "传送点", (80, 30, 22, 18))
        coverage = np.ones(self.image.shape[:2], dtype=bool)
        coverage[30, 80] = False
        coverage[58:76, 1018:1040] = False
        _, result = annotate_map(self.image, self.catalog, coverage=coverage)
        self.assertEqual([(p["x"], p["y"]) for p in result["points"]], [(1099, 67)])
        with self.assertRaisesRegex(ValueError, "尺寸"):
            annotate_map(self.image, self.catalog, coverage=coverage[:, :-1])

    def test_field_sample_can_reference_checked_detail_and_keeps_native_center(self):
        detail = self.catalog / "checked-detail.png"
        cv2.imencode(".png", self.image[:, :100])[1].tofile(detail)
        coverage = np.ones(self.image.shape[:2], dtype=bool)
        sample = save_example(self.image, self.catalog, "star_node", "星脉节点", (80, 30, 22, 18),
                              coverage=coverage, detail_image=detail, source_name="field.png")
        _, report = annotate_map(self.image, self.catalog, coverage=coverage)
        self.assertEqual(report["points"][0]["x"], 91)
        self.assertEqual(report["points"][0]["y"], 39)
        info = report["calibrations"][report["points"][0]["template"]]
        self.assertEqual(info["detail_image"]["name"], detail.name)
        self.assertEqual(len(info["detail_image"]["sha256"]), 64)
        self.assertEqual(info["source_rect"], [80, 30, 22, 18])
        self.assertEqual(info["source_image"], "field.png")
        self.assertTrue(sample.with_suffix(".json").is_file())
        coverage[30, 80] = False
        with self.assertRaisesRegex(ValueError, "有效区域"):
            save_example(self.image, self.catalog, "invalid", "不可见", (80, 30, 22, 18), coverage=coverage)
        self.assertFalse((self.catalog / "invalid").exists())

    def test_transparent_background_matches_on_different_terrain(self):
        icon = self.icon.copy()
        alpha = np.zeros(icon.shape[:2], np.uint8)
        cv2.circle(alpha, (11, 9), 8, 255, -1)
        test_image = self.image[:, :180].copy()
        for y, x in [(25, 5), (70, 110)]:
            patch = test_image[y:y + 18, x:x + 22]
            patch[alpha != 0] = icon[alpha != 0]
        target = self.catalog / "site"
        target.mkdir()
        cv2.imencode(".png", np.dstack((icon, alpha)))[1].tofile(target / "alpha.png")
        _, report = annotate_map(test_image, self.catalog)
        self.assertEqual({(p["x"], p["y"]) for p in report["points"]}, {(91, 39), (16, 34), (121, 79)})

    def test_rejects_invalid_box_and_type(self):
        for kind, bbox in [("../outside", (10, 10, 20, 20)), ("teleport", (1150, 3, 30, 20))]:
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                save_example(self.image, self.catalog, kind, "传送点", bbox)

    def test_filter_requires_page_title_row_labels_and_full_rows(self):
        image = np.full((1080, 1920, 3), 80, dtype=np.uint8)
        for y in (216, 280, 344):
            cv2.rectangle(image, (1497, y - 24), (1870, y + 24), (252, 252, 252), -1)
            cv2.circle(image, (1517, y), 11, (30, 170, 90), -1)
            cv2.rectangle(image, (1516, y - 5), (1521, y + 3), (80, 85, 216), -1)
            cv2.putText(image, "name", (1543, y + 4), 0, 0.6, (65, 55, 46), 1)
        image[340:520] = 80
        with (
            patch("tools.world_map.legend._recognize", return_value=[("角色", 1)]),
            self.assertRaisesRegex(ValueError, "未确认"),
        ):
            read_legend(image, self.catalog)
        self.assertFalse(list(self.catalog.iterdir()))
        with patch("tools.world_map.legend._recognize", return_value=[("筛选", 0.99),
                   ("星脉节点", 0.99), ("未知类别", 0.97)]) as recognize:
            self.assertEqual(read_legend(image, self.catalog), ["star_node"])
            self.assertEqual(len(recognize.call_args.args[0]), 3)
        self.assertTrue((self.catalog / "star_node/legend.png").is_file())

    def test_map_title_has_to_be_recognized_with_confidence(self):
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        for label, confidence, expected in [("冒险地图", 0.99, True), ("冒险地图", 0.6, False),
                                            ("冒险商店", 0.99, False)]:
            with self.subTest(label=label, confidence=confidence), patch(
                "tools.world_map.legend._recognize", return_value=[(label, confidence), ("筛选", 1), ("世界地图", 1), ("", 0), ("", 0)]
            ):
                self.assertEqual(is_adventure_map(blank), expected)

    def test_legend_icon_recognized_at_larger_scale_on_native_map(self):
        rgb = self.icon.copy()
        alpha = np.full(rgb.shape[:2], 255, np.uint8)
        target = self.catalog / "star_node"
        target.mkdir()
        cv2.imencode(".png", np.dstack((rgb, alpha)))[1].tofile(target / "legend.png")
        image = np.full((130, 210, 3), (60, 110, 88), dtype=np.uint8)
        scaled = cv2.resize(rgb, (44, 36))
        image[60:96, 120:164] = scaled
        _, report = annotate_map(image, self.catalog)
        self.assertEqual([(p["type"], p["x"], p["y"]) for p in report["points"]], [("star_node", 142, 78)])
