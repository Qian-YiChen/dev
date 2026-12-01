import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from tools.world_map import legend, node_filter


class NodeFilterTest(unittest.TestCase):
    def test_title_alone_cannot_authorize_drag_and_real_sidebars_are_distinct(self):
        image = np.full((1080, 1920, 3), 228, np.uint8)
        image[121:127, 1470:1880] = 67
        for expected, words in (
            ("map", ["冒险地图", "筛选", "世界地图", "", ""]),
            ("filter", ["", "", "", "筛选", ""]),
            ("detail", ["冒险地图", "", "", "", "狼嚎平原·星脉节点"]),
            ("unknown", ["冒险地图", "", "", "", ""]),
        ):
            with (
                self.subTest(expected=expected),
                patch.object(legend, "_recognize", return_value=[(s, 1) for s in words]),
            ):
                self.assertEqual(legend.adventure_view(image), expected)
                self.assertEqual(legend.is_adventure_map(image), expected == "map")

    def test_dismiss_never_clicks_an_unidentified_screen_or_a_clear_map(self):
        image = np.zeros((360, 640, 3), np.uint8)
        game = Mock()
        with patch.object(node_filter, "adventure_view", return_value="map"):
            self.assertIs(node_filter._close(game, image), image)
        with (
            patch.object(node_filter, "adventure_view", return_value="unknown"),
            self.assertRaisesRegex(RuntimeError, "停止关闭"),
        ):
            node_filter._close(game, image)
        game.click.assert_not_called()

    def test_ocr_failure_on_detail_restores_an_initially_hidden_filter(self):
        self._check_transaction(fail_detail=True)

    def test_verified_sample_is_saved_and_closed_before_yielding(self):
        self._check_transaction(fail_detail=False)

    def _check_transaction(self, *, fail_detail):
        game = Mock()
        states = ("map", "filter", "detail")
        frames = {state: np.full((1080, 1920, 3), i, np.uint8) for i, state in enumerate(states)}
        state = "map"
        checked = False

        def click(point):
            nonlocal state, checked
            if point == (1850, 614) and state == "map":
                state = "filter"
            elif point == (1864, 215) and state == "filter":
                checked = not checked
            elif point == (522, 600) and state == "map":
                state = "detail"
            elif point == (820, 580) and state in ("filter", "detail"):
                state = "map"
            else:
                self.fail(f"Unexpected click on {state}: {point}")

        game.click.side_effect = click
        game.frame.side_effect = lambda: frames[state]
        with ExitStack() as stack:
            path = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            stack.enter_context(
                patch.object(node_filter, "adventure_view", side_effect=lambda frame: states[int(frame[0, 0, 0])])
            )
            stack.enter_context(
                patch.object(
                    node_filter,
                    "read_filter_rows",
                    side_effect=lambda _: [SimpleNamespace(kind="star_node", y=215, checked=checked)],
                )
            )
            stack.enter_context(patch.object(node_filter, "changed_icons", return_value=[(492, 565, 58, 70)]))
            stack.enter_context(patch("tools.world_map.probe.locate", return_value=(522, 600, 1)))
            stack.enter_context(patch("tools.world_map.__main__.write_png"))
            stack.enter_context(patch.object(node_filter, "node_template_mask", return_value=None))
            save = stack.enter_context(patch.object(node_filter, "save_example"))
            stack.enter_context(
                patch.object(
                    node_filter,
                    "teleport_action_text",
                    side_effect=ValueError("OCR failed") if fail_detail else None,
                    return_value="传送",
                )
            )
            if fail_detail:
                with (
                    self.assertRaisesRegex(ValueError, "OCR failed"),
                    node_filter.visible_nodes(game, frames["map"], path, path),
                ):
                    self.fail("Unexpected context entry")
                save.assert_not_called()
            else:
                with node_filter.visible_nodes(game, frames["map"], path, path) as fresh:
                    self.assertIs(fresh, frames["map"])
                    self.assertTrue(checked)
                save.assert_called_once()
        self.assertEqual(state, "map")
        self.assertFalse(checked)
