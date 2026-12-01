import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from tools.world_map import capture


class MapCaptureTest(unittest.TestCase):
    def setUp(self):
        self.game = capture.GameMapWindow()
        self.game._window = SimpleNamespace(hwnd=7)
        self.game._device = object()
        self.game._size = (120, 96)
        self.frame = np.zeros((96, 120, 3), dtype=np.uint8)

    def test_only_project_manual_capture_supplies_pixels(self):
        with (
            patch.object(self.game, "_check_foreground", return_value=False) as check,
            patch.object(capture, "capture_manual_frame", return_value=self.frame) as manual,
        ):
            self.assertIs(self.game.frame(), self.frame)
        manual.assert_called_once_with(self.game._device)
        self.assertEqual(check.call_count, 2)

    def test_resized_frame_is_rejected_without_scaling(self):
        with (
            patch.object(self.game, "_check_foreground", return_value=False),
            patch.object(capture, "capture_manual_frame", return_value=self.frame[2:]),
            self.assertRaises(capture.ManualCaptureError),
        ):
            self.game.frame()

    def test_losing_focus_never_reactivates_during_capture(self):
        with (
            patch.object(capture.win32gui, "GetForegroundWindow", return_value=9),
            patch.object(capture, "capture_manual_frame") as manual,
            self.assertRaises(capture.ManualCaptureError),
        ):
            self.game.frame()
        manual.assert_not_called()

    def test_transient_null_focus_recovers_without_activation(self):
        with (
            patch.object(capture.win32gui, "GetForegroundWindow", side_effect=[0, 0, 7, 7]),
            patch.object(capture.win32gui, "IsIconic", return_value=False),
            patch.object(capture.win32gui, "GetClientRect", return_value=(0, 0, 120, 96)),
            patch.object(capture.time, "sleep"),
            patch.object(capture, "active_and_send_mouse_delta") as activate,
            patch.object(capture, "capture_manual_frame", return_value=self.frame),
        ):
            self.assertIs(self.game.frame(), self.frame)
        activate.assert_not_called()

    def test_startup_accepts_delayed_activation_after_uac(self):
        window = capture._CaptureWindow.__new__(capture._CaptureWindow)
        window.allow_activation = True
        window.hwnd = 7
        with (
            patch.object(capture, "_foreground", side_effect=[9, 0, 7]),
            patch.object(capture.win32gui, "IsIconic", return_value=False),
            patch.object(capture.time, "sleep"),
            patch.object(capture, "active_and_send_mouse_delta", return_value=False) as activate,
        ):
            window.bring_to_front()
        self.assertEqual(activate.call_count, 2)

    def test_discarded_capture_after_null_focus_gets_fresh_frame(self):
        with (
            patch.object(self.game, "_check_foreground", return_value=False),
            patch.object(capture.win32gui, "GetForegroundWindow", return_value=0),
            patch.object(
                capture, "capture_manual_frame", side_effect=[capture.ManualCaptureError(), self.frame]
            ) as grab,
        ):
            self.assertIs(self.game.frame(), self.frame)
        self.assertEqual(grab.call_count, 2)

    def test_losing_focus_during_drag_releases_button(self):
        move = Mock(side_effect=[None, capture.ManualCaptureError("焦点切走")])
        with (
            patch.object(self.game, "_check_foreground", return_value=False),
            patch.object(self.game, "_move", move),
            patch.object(capture.time, "sleep"),
            patch.object(capture.win32api, "GetAsyncKeyState", return_value=0),
            patch.object(capture, "_send_mouse") as button,
            self.assertRaises(capture.ManualCaptureError),
        ):
            self.game.drag((55, 60), (12, 3))
        self.assertEqual(button.call_args_list, [call(capture.MOUSEINPUT.LEFTDOWN), call(capture.MOUSEINPUT.LEFTUP)])

    def test_drag_waits_for_the_final_still_frame(self):
        self.game._needs_settle = True
        moved = self.frame.copy()
        moved[:] = 255
        frames = [self.frame, moved, self.frame, self.frame.copy(), self.frame.copy()]
        with patch.object(self.game, "_capture", side_effect=frames) as grab, patch.object(capture.time, "sleep"):
            self.assertIs(self.game.frame(), frames[-1])
        self.assertEqual(grab.call_count, len(frames))
        self.assertFalse(self.game._needs_settle)

    def test_zoom_sends_wheel_without_clicking_until_two_stable_steps(self):
        zoomed = np.full_like(self.frame, 255)
        with (
            patch.object(self.game, "_check_foreground", return_value=False),
            patch.object(self.game, "_move") as move,
            patch.object(capture.time, "sleep"),
            patch.object(self.game, "frame", side_effect=[self.frame, zoomed, zoomed, zoomed]),
            patch.object(capture, "_send_mouse") as send,
        ):
            self.assertIs(self.game.zoom_in(), zoomed)
        self.assertEqual(move.call_args_list, [call((60, 48))] * 3)
        self.assertEqual(send.call_args_list, [call(capture.MOUSEINPUT.WHEEL, 120)] * 3)

    def test_zoom_does_not_treat_a_still_map_at_75_percent_as_maximum(self):
        with (
            patch.object(self.game, "_check_foreground"), patch.object(self.game, "scroll"),
            patch.object(self.game, "click") as plus, patch.object(capture.time, "sleep"),
            patch.object(self.game, "frame", return_value=self.frame),
            patch("tools.world_map.zoom.zoom_fraction", side_effect=[0.747, 0.747, 0.747, 1.0]),
        ):
            self.assertIs(self.game.zoom_in(), self.frame)
            plus.assert_called_once()

    def test_already_maximum_does_not_send_input(self):
        with (
            patch.object(self.game, "_check_foreground"), patch.object(self.game, "scroll") as scroll,
            patch.object(self.game, "frame", return_value=self.frame),
            patch("tools.world_map.zoom.zoom_fraction", return_value=1.0),
        ):
            self.assertIs(self.game.zoom_in(), self.frame)
            scroll.assert_not_called()

    def test_input_tells_user_when_game_has_higher_integrity(self):
        with (
            patch.object(self.game, "_check_foreground", return_value=False),
            patch.object(capture.win32process, "GetWindowThreadProcessId", return_value=(8, 9)),
            patch.object(capture, "_integrity_level", side_effect=[8192, 12288]),
            patch.object(capture.win32api, "SetCursorPos") as move,
            self.assertRaisesRegex(RuntimeError, "管理员身份"),
        ):
            self.game._move((10, 10))
        move.assert_not_called()

    def test_click_opens_a_single_map_control_then_settles(self):
        with (
            patch.object(self.game, "_check_foreground", return_value=False),
            patch.object(self.game, "_move") as move,
            patch.object(capture.win32api, "GetAsyncKeyState", return_value=0),
            patch.object(capture.time, "sleep"),
            patch.object(capture, "_send_mouse") as send,
        ):
            self.game.click((33, 66))
        move.assert_called_once_with((33, 66))
        self.assertEqual(send.call_args_list, [call(capture.MOUSEINPUT.LEFTDOWN), call(capture.MOUSEINPUT.LEFTUP)])
        self.assertTrue(self.game._needs_settle)

    def test_setcursorpos_error_zero_has_actionable_message(self):
        self.game._input_checked = True
        with (
            patch.object(self.game, "_check_foreground", return_value=False),
            patch.object(capture.win32gui, "ClientToScreen", return_value=(10, 10)),
            patch.object(capture.win32gui, "WindowFromPoint", return_value=7),
            patch.object(capture.win32api, "SetCursorPos", side_effect=capture.pywintypes.error(0, "SetCursorPos", "")),
            self.assertRaisesRegex(capture.ManualCaptureError, "定位鼠标"),
        ):
            self.game._move((10, 10))

    def test_passive_resume_waits_without_activation_and_discards_old_frame(self):
        self.game.resume_seconds = 45
        fresh = np.full_like(self.frame, 73)
        with (
            patch.object(capture.win32gui, "GetForegroundWindow", side_effect=[7, 9, 9, 7, 7, 7]),
            patch.object(capture.win32gui, "IsIconic", return_value=False),
            patch.object(capture.win32gui, "GetClientRect", return_value=(0, 0, 120, 96)),
            patch.object(capture.time, "sleep"),
            patch.object(capture, "active_and_send_mouse_delta") as activate,
            patch.object(capture, "capture_manual_frame", side_effect=[self.frame, fresh]),
        ):
            self.assertIs(self.game.frame(), fresh)
        activate.assert_not_called()

    def test_passive_resume_rejects_changed_dimensions(self):
        self.game.resume_seconds = 45
        with (
            patch.object(capture.win32gui, "GetForegroundWindow", side_effect=[9, 7]),
            patch.object(capture.win32gui, "IsIconic", return_value=False),
            patch.object(capture.win32gui, "GetClientRect", return_value=(0, 0, 100, 96)),
            patch.object(capture.time, "sleep"),
            self.assertRaisesRegex(capture.ManualCaptureError, "尺寸发生变化"),
        ):
            self.game.frame()

    def test_passive_resume_timeout(self):
        self.game.resume_seconds = 2
        with (
            patch.object(capture.win32gui, "GetForegroundWindow", return_value=9),
            patch.object(capture.time, "monotonic", side_effect=[10, 12]),
            patch.object(capture, "active_and_send_mouse_delta") as activate,
            self.assertRaisesRegex(capture.ManualCaptureError, "超时"),
        ):
            self.game.frame()
        activate.assert_not_called()

    def test_resume_releases_interrupted_drag_before_waiting_for_next_frame(self):
        self.game.resume_seconds = 45
        with (
            patch.object(self.game, "_check_foreground", return_value=False),
            patch.object(self.game, "_move", side_effect=[None, capture._FocusLost()]) as move,
            patch.object(capture.time, "sleep"),
            patch.object(capture.win32api, "GetAsyncKeyState", return_value=0),
            patch.object(capture, "_send_mouse") as send,
        ):
            self.game.drag((50, 40), (90, 40))
        self.assertTrue(move.call_args.kwargs["held"])
        self.assertTrue(self.game._needs_settle)
        self.assertEqual(send.call_args_list, [call(capture.MOUSEINPUT.LEFTDOWN), call(capture.MOUSEINPUT.LEFTUP)])

    def test_scroll_targets_location_and_bounds_wheel_events(self):
        with (
            patch.object(self.game, "_check_foreground", return_value=False),
            patch.object(self.game, "_move") as move,
            patch.object(capture.time, "sleep"),
            patch.object(capture, "_send_mouse") as send,
        ):
            self.game.scroll((31, 52), -2)
            with self.assertRaises(ValueError):
                self.game.scroll((31, 52), -99)
        self.assertEqual(move.call_args_list, [call((31, 52))] * 2)
        self.assertEqual(send.call_args_list, [call(capture.MOUSEINPUT.WHEEL, -120)] * 2)
        self.assertTrue(self.game._needs_settle)
