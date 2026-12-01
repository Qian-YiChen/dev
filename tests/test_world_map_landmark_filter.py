import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from tools.world_map import landmark_filter as filters
from tools.world_map import legend
from tools.world_map.legend import FilterRow


class LandmarkPanel:
    def __init__(self):
        self.state = {
            "star_node": False,
            "merchant": False,
            "target_pin_1": False,
            "regional_commission": False,
            "gathering_building": True,
        }
        self.pages = [("star_node", "merchant", "target_pin_1", "gathering_building"), ("regional_commission",)]
        self.page = 0
        self.open = False
        self.clicks = []

    def open_panel(self, _game, _frame):
        self.open = True
        return self.frame()

    def close_panel(self, _game, _page):
        self.open = False
        return self.frame()

    def frame(self):
        return self.page if self.open else "map"

    def rows(self, page):
        return [FilterRow(kind, kind, 215 + i * 64, self.state[kind], None) for i, kind in enumerate(self.pages[page])]

    def scroll(self, _point, ticks):
        self.page = max(0, min(self.page + (1 if ticks < 0 else -1), len(self.pages) - 1))

    def click(self, point):
        kind = self.pages[self.page][(point[1] - 215) // 64]
        self.state[kind] = not self.state[kind]
        self.clicks.append(kind)


class OpenFilterPanelTest(unittest.TestCase):
    def test_open_retries_only_when_the_plain_map_stays_visible(self):
        for frames, clicks in ((["map", "map", "panel"], 2), (["map", "panel"], 1), (["panel"], 1)):
            with self.subTest(frames=frames):
                game = Mock()
                game.frame.side_effect = frames
                with (patch.object(filters, "is_adventure_map", side_effect=lambda page: page == "map"),
                      patch.object(filters, "_point", return_value=(1850, 614)), patch.object(filters, "sleep")):
                    self.assertEqual(filters._open_panel(game, "map"), "panel")
                self.assertEqual(game.click.call_count, clicks)


class LandmarkFilterTest(unittest.TestCase):
    def setUp(self):
        self.panel = LandmarkPanel()
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.catalog = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for kind in self.panel.state:
            path = self.catalog / kind / "legend.png"
            path.parent.mkdir()
            path.touch()
        stack.enter_context(patch.object(filters, "_point", side_effect=lambda _page, x, y: (x, y)))
        stack.enter_context(patch.object(filters, "read_filter_rows", side_effect=self.panel.rows))
        stack.enter_context(patch.object(filters, "_open_panel", side_effect=self.panel.open_panel))
        stack.enter_context(patch.object(filters, "_close", side_effect=self.panel.close_panel))

    def test_selects_known_rows_across_pages_and_restores_including_on_error(self):
        original = self.panel.state.copy()
        report = {}
        with (
            self.assertRaisesRegex(RuntimeError, "中断"),
            filters.visible_landmarks(self.panel, "map", self.catalog, report=report) as frame,
        ):
            self.assertEqual(frame, "map")
            self.assertTrue(all(self.panel.state[k] for k in report["visible"]))
            self.assertEqual(report["visible"], ["gathering_building", "merchant", "regional_commission"])
            self.assertFalse(self.panel.state["star_node"])
            self.assertFalse(self.panel.state["target_pin_1"])
            raise RuntimeError("中断")
        self.assertEqual(self.panel.state, original)
        self.assertFalse(self.panel.open)
        self.assertEqual(report["restored"], ["merchant", "regional_commission"])

    def test_subset_and_unverified_categories(self):
        report = {}
        with filters.visible_landmarks(self.panel, "map", self.catalog, kinds=["merchant", "kibo_duel"], report=report):
            self.assertTrue(self.panel.state["merchant"])
            self.assertFalse(self.panel.state["regional_commission"])
            self.assertEqual(report["visible"], ["merchant"])
            self.assertEqual(report["unverified"], ["kibo_duel"])
        self.assertEqual(self.panel.clicks, ["merchant", "merchant"])

    def test_empty_resume_set_and_unsafe_custom_type(self):
        report = {}
        with filters.visible_landmarks(self.panel, "map", self.catalog, kinds=[], report=report):
            self.assertFalse(self.panel.open)
        self.assertEqual(report["visible"], [])
        with (
            self.assertRaises(ValueError),
            filters.visible_landmarks(self.panel, "map", self.catalog, kinds=["target_pin_1"]),
        ):
            self.fail("unexpected custom filter")
        self.assertEqual(self.panel.clicks, [])

    def test_changes_not_confirmed_after_click_are_rolled_back(self):
        raised = False

        def rows(page):
            nonlocal raised
            if self.panel.state["merchant"] and not raised:
                raised = True
                raise ValueError("OCR failed")
            return self.panel.rows(page)

        with (
            patch.object(filters, "read_filter_rows", side_effect=rows),
            self.assertRaisesRegex(ValueError, "OCR failed"),
            filters.visible_landmarks(self.panel, "map", self.catalog, kinds=["merchant"]),
        ):
            self.fail("unexpected context entry")
        self.assertFalse(self.panel.state["merchant"])
        self.assertFalse(self.panel.open)

    def test_matches_both_orange_and_gray_verified_rows_on_parchment(self):
        image = np.full((1080, 1920, 3), 228, np.uint8)
        for y, color in ((215, (61, 150, 235)), (279, (135, 142, 147))):
            cv2.putText(image, "Item", (1540, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (65, 62, 58), 2)
            for x in range(1695, 1816, 4):
                cv2.line(image, (x, y), (x + 1, y), color, 1)
        with patch.object(legend, "_recognize", return_value=[("筛选", 1), ("商人", 1), ("奇波对决", 1)]):
            rows = legend.read_filter_rows(image)
        self.assertEqual([(r.kind, r.checked, r.y) for r in rows], [("merchant", True, 215), ("kibo_duel", False, 279)])
        with patch.object(legend, "_recognize", return_value=[("筛选", 1), ("营地", 0.99), ("目标点1", 1)]):
            rows = legend.read_filter_rows(image, all_rows=True)
        self.assertEqual([r.label for r in rows], ["营地", "目标点1"])
        initial = [("筛选", 1), ("营地", 0.91), ("目标点1", 1)]
        for reread in ([("营地", 0.74)], [("其他名称", 0.99)]):
            with (patch.object(legend, "_recognize", side_effect=[initial, reread]),
                  self.assertRaisesRegex(ValueError, "不清楚")):
                legend.read_filter_rows(image, all_rows=True)
        with patch.object(legend, "_recognize", side_effect=[initial, [("营地", 0.999)]]):
            rows = legend.read_filter_rows(image, all_rows=True)
        self.assertEqual([(r.label, r.checked) for r in rows], [("营地", True), ("目标点1", False)])


class CleanFiltersTest(unittest.TestCase):
    def test_filter_animation_is_rechecked_at_the_same_position(self):
        page = self.frame()
        with (patch.object(filters, "_all_rows", side_effect=[ValueError("筛选行未清晰"), self.rows(page)]),
              patch.object(filters, "sleep")):
            settled, rows = filters._read_page(self.game, page)
        self.assertEqual(rows, self.rows(settled))
        self.assertEqual(self.index, page.index)
        self.assertFalse(self.clicks)

    def setUp(self):
        self.pages = [("星脉节点", "目标点1", "港口向导"), ("港口向导", "商人", "地区委托")]
        self.state = {"星脉节点": True, "目标点1": False, "港口向导": True, "商人": False, "地区委托": True}
        self.index = 1
        self.closed = False
        self.clicks = []
        self.game = SimpleNamespace(frame=self.frame, click=self.click, scroll=self.scroll)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(filters, "_open_panel", side_effect=lambda *_: self.frame()))
        stack.enter_context(patch.object(filters, "_close", side_effect=self.close))
        stack.enter_context(patch.object(filters, "_all_rows", side_effect=self.rows))
        stack.enter_context(patch.object(filters, "select_all_checked", side_effect=lambda _: all(self.state.values())))
        stack.enter_context(patch.object(filters, "_bottom_clipped", return_value=False))

    def frame(self):
        return SimpleNamespace(index=self.index, shape=(1080, 1920, 3))

    def rows(self, frame):
        return [FilterRow(legend._kind(label) or label, label, 215+64*i, self.state[label], None)
                for i, label in enumerate(self.pages[frame.index])]

    def scroll(self, _point, ticks):
        self.index = min(len(self.pages)-1, max(0, self.index + (1 if ticks < 0 else -1)))

    def click(self, point):
        if point == (1860, 128):
            self.assertTrue(all(self.state.values()))
            self.clicks.append("全选标记点")
            self.state = dict.fromkeys(self.state, False)
            return
        label = self.pages[self.index][(point[1]-215)//64]
        self.assertTrue(self.state[label])
        self.state[label] = False
        self.clicks.append(label)

    def close(self, _game, _page):
        self.closed = True
        return "plain map"

    def test_overlapping_pages_clear_custom_and_unknown_without_reenabling_anything(self):
        report = {}
        self.assertEqual(filters.clean_filters(self.game, "map", report=report), "plain map")
        self.assertTrue(self.closed)
        self.assertTrue(report["all_off"])
        self.assertFalse(report["master_cleared"])
        self.assertEqual(report["checked_rows"], ["星脉节点", "目标点1", "港口向导", "商人", "地区委托"])
        self.assertEqual(self.clicks, ["星脉节点", "港口向导", "地区委托"])
        self.assertFalse(any(self.state.values()))

    def test_checked_master_clears_all_pages_and_verifies_every_row(self):
        self.state = dict.fromkeys(self.state, True)
        report = {}
        filters.clean_filters(self.game, "map", report=report)
        self.assertTrue(report["master_cleared"])
        self.assertEqual(self.clicks, ["全选标记点"])
        self.assertEqual(set(report["checked_rows"]), set(self.state))

    def test_verified_all_off_makes_no_toggle(self):
        self.state = dict.fromkeys(self.state, False)
        filters.clean_filters(self.game, "map")
        self.assertTrue(self.closed)
        self.assertEqual(self.clicks, [])

    def test_skipped_rows_or_clipped_last_row_prevent_a_clean_map_claim(self):
        self.pages[1] = ("商人", "地区委托")
        report = {}
        with self.assertRaisesRegex(RuntimeError, "漏行"):
            filters.clean_filters(self.game, "map", report=report)
        self.assertFalse(report["all_off"])
        self.assertFalse(self.closed)
        self.pages[1] = ("港口向导", "商人", "地区委托")
        with patch.object(filters, "_bottom_clipped", return_value=True), self.assertRaisesRegex(RuntimeError, "末尾"):
            filters.clean_filters(self.game, "map", report=report)
        self.assertFalse(self.closed)

    def test_second_pass_rejects_a_previously_disabled_row_that_was_reenabled_offscreen(self):
        original = self.game.scroll
        def scroll(point, ticks):
            if self.index == 1 and ticks == 2:
                self.state["星脉节点"] = True
            original(point, ticks)
        self.game.scroll = scroll
        report = {}
        with self.assertRaisesRegex(RuntimeError, "复核"):
            filters.clean_filters(self.game, "map", report=report)
        self.assertFalse(report["all_off"])
        self.assertFalse(self.closed)
