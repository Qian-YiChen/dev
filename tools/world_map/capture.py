"""Grab the game client at native resolution and drag its foreground map."""

import ctypes
import math
import os
import threading
import time
from contextlib import closing
from types import SimpleNamespace

import cv2
import numpy as np
import pywintypes
import win32api
import win32con
import win32gui
import win32process
import win32security
from ok.device.capture import WindowsGraphicsCaptureMethod
from pynput._util.win32 import INPUT, MOUSEINPUT, INPUT_union, SendInput

from src.config import config
from src.core.game_window import ManualCaptureError, capture_manual_frame, find_game_hwnd
from src.interaction.mouse import active_and_send_mouse_delta


class _FocusLost(ManualCaptureError):
    """A foreground switch interrupted an input gesture."""


def _foreground():
    """Windows can report a null HWND during a transition between desktops/windows."""
    for _ in range(6):
        hwnd = win32gui.GetForegroundWindow()
        if hwnd:
            return hwnd
        time.sleep(0.03)
    return win32gui.GetForegroundWindow()


class _CaptureWindow:
    """An immutable HWND selection for ok-script's WGC and manual capture APIs."""

    def __init__(self, hwnd):
        self.hwnd = self.top_hwnd = hwnd
        self.app_exit_event = threading.Event()
        self.allow_activation = True
        self.do_update_window_size()

    @property
    def exists(self):
        return win32gui.IsWindow(self.hwnd)

    @property
    def capture_target_signature(self):
        return self.hwnd, self.width, self.height

    def do_update_window_size(self):
        _, _, self.width, self.height = win32gui.GetClientRect(self.hwnd)

    def bring_to_front(self):
        if not self.allow_activation:
            if _foreground() == self.hwnd and not win32gui.IsIconic(self.hwnd):
                return
            raise ManualCaptureError("游戏已失去焦点，已停止地图采集。")
        for _ in range(5):
            if _foreground() == self.hwnd and not win32gui.IsIconic(self.hwnd):
                return
            active_and_send_mouse_delta(self.hwnd, only_activate=True, delay=0.08)
            time.sleep(0.15)
        if _foreground() != self.hwnd or win32gui.IsIconic(self.hwnd):
            raise ManualCaptureError("未能将世界地图置于前台，请切回游戏地图后重试。")


def _send_mouse(flags, data=0):
    event = INPUT(type=INPUT.MOUSE, value=INPUT_union(mi=MOUSEINPUT(dwFlags=flags, mouseData=data)))
    if SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
        raise RuntimeError("Windows 拒绝向游戏发送鼠标事件。请以与游戏相同的权限运行地图工具。")


def _integrity_level(pid):
    access = win32con.PROCESS_QUERY_LIMITED_INFORMATION
    with (
        closing(win32api.OpenProcess(access, False, pid)) as process,
        closing(win32security.OpenProcessToken(process, win32con.TOKEN_QUERY)) as token,
    ):
        sid = win32security.GetTokenInformation(token, win32security.TokenIntegrityLevel)[0]
        return sid.GetSubAuthority(sid.GetSubAuthorityCount() - 1)


class GameMapWindow:
    """A separate capture session. Opening it never starts the game or ok-ap."""

    def __init__(self, resume_seconds=0):
        if not math.isfinite(resume_seconds) or resume_seconds < 0:
            raise ValueError("等待切回游戏的秒数必须是非负有限值。")
        self.resume_seconds = resume_seconds
        self._window = None
        self._device = None
        self._dpi_context = None
        self._size = None
        self._needs_settle = False
        self._input_checked = False
        self.park_cursor_for_map = False

    def __enter__(self):
        # Thread-local context keeps WGC pixels, ClientToScreen and cursor positions
        # in the same physical coordinate space on mixed-DPI monitors.
        change_dpi = ctypes.windll.user32.SetThreadDpiAwarenessContext
        change_dpi.argtypes = [ctypes.c_void_p]
        change_dpi.restype = ctypes.c_void_p
        self._dpi_context = change_dpi(-4)  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
        if not self._dpi_context:
            raise RuntimeError("无法启用每显示器 DPI 感知，已取消采集。")
        try:
            hwnd = find_game_hwnd(config["windows"], timeout=0)
            if not hwnd:
                raise RuntimeError("未找到蓝色星原窗口，请在游戏中打开世界地图后再运行。")
            window = self._window = _CaptureWindow(hwnd)
            if win32gui.IsIconic(hwnd) or win32gui.GetForegroundWindow() != hwnd:
                try:
                    window.bring_to_front()
                except ManualCaptureError:
                    if not self.resume_seconds:
                        raise
            self._check_foreground()
            window.allow_activation = False
            window.do_update_window_size()
            self._size = window.width, window.height
            if min(self._size) <= 0:
                raise RuntimeError("当前游戏客户区没有可截图的画面。")
            method = WindowsGraphicsCaptureMethod(window)
            self._device = SimpleNamespace(hwnd_window=window, capture_method=method)
            if not method.connected():
                raise RuntimeError("Windows 图形捕获（WGC）无法连接游戏窗口。")
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc, traceback):
        try:
            if self._window is not None:
                self._window.app_exit_event.set()
            if self._device is not None:
                self._device.capture_method.close()
        finally:
            self._window = None
            self._device = None
            self._size = None
            self._needs_settle = False
            self._input_checked = False
            if self._dpi_context is not None:
                ctypes.windll.user32.SetThreadDpiAwarenessContext(self._dpi_context)
                self._dpi_context = None

    def _check_foreground(self, *, allow_wait=True):
        if self._window is None:
            raise RuntimeError("地图截图会话尚未打开。")
        hwnd = self._window.hwnd
        foreground = _foreground() if allow_wait and not self.resume_seconds else win32gui.GetForegroundWindow()
        interrupted = foreground != hwnd or win32gui.IsIconic(hwnd)
        if interrupted:
            if not allow_wait or not self.resume_seconds:
                raise _FocusLost("游戏已失去焦点，已停止地图采集。")
            print(f"游戏已失去焦点，请在 {self.resume_seconds:g} 秒内切回原地图。", flush=True)
            deadline = time.monotonic() + self.resume_seconds
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _FocusLost("等待切回游戏超时，已停止地图采集。")
                time.sleep(min(0.25, remaining))
                if win32gui.GetForegroundWindow() == hwnd and not win32gui.IsIconic(hwnd):
                    break
        if self._size is not None and win32gui.GetClientRect(hwnd)[2:] != self._size:
            raise ManualCaptureError("游戏客户区尺寸发生变化，请重新采集该地图。")
        return interrupted

    def _capture(self):
        for attempt in range(2):
            self._check_foreground()
            try:
                frame = capture_manual_frame(self._device)
            except ManualCaptureError:
                if attempt or (
                    not self.resume_seconds and win32gui.GetForegroundWindow() not in (0, self._window.hwnd)
                ):
                    raise
                continue
            if self._check_foreground():
                continue  # A frame taken before the foreground switch is stale.
            if frame.shape[:2] != self._size[::-1]:
                raise ManualCaptureError("截图与游戏客户区尺寸不一致，请重新连接游戏。")
            return frame
        raise ManualCaptureError("截图时游戏焦点连续变化，请重新采集。")

    def frame(self):
        if self.park_cursor_for_map:
            # Outside the content mask and away from map controls. Park after
            # releasing the drag so a game-rendered pointer is never stitched.
            w, h = self._size
            self._position_before_input((round(w * 0.07), h // 2))
        frame = self._capture()
        if not self._needs_settle:
            return frame
        # Compare native-pixel samples of the map interior after a drag. Ignore
        # small animated icons; require two stable intervals to let inertia stop.
        previous = self._sample(frame)
        stable_intervals = 0
        for _ in range(20):
            time.sleep(0.10)
            frame = self._capture()
            current = self._sample(frame)
            changed = np.count_nonzero(cv2.absdiff(current, previous) > 4)
            stable_intervals = stable_intervals + 1 if changed < current.size * 0.02 else 0
            if stable_intervals >= 2:
                self._needs_settle = False
                return frame
            previous = current
        raise RuntimeError("地图画面仍在移动，已暂停采集。")

    @staticmethod
    def _sample(frame):
        h, w = frame.shape[:2]
        return cv2.cvtColor(frame[h // 4 : 3 * h // 4 : 3, w // 4 : 3 * w // 4 : 3], cv2.COLOR_BGR2GRAY)

    def _move(self, point, *, held=False):
        self._check_foreground(allow_wait=not held)
        hwnd = self._window.hwnd
        if not self._input_checked:
            try:
                _, game_pid = win32process.GetWindowThreadProcessId(hwnd)
                if _integrity_level(os.getpid()) < _integrity_level(game_pid):
                    raise RuntimeError("游戏进程的 Windows 权限高于地图工具。请以管理员身份运行地图工具。")
            except pywintypes.error:
                # Some systems do not allow reading a target token. In that case,
                # let the actual foreground input operation report its result.
                pass
            self._input_checked = True
        screen = win32gui.ClientToScreen(hwnd, point)
        hit = win32gui.WindowFromPoint(screen)
        if hit != hwnd and not win32gui.IsChild(hwnd, hit):
            raise ManualCaptureError("拖动区域被其他窗口遮挡或位于屏幕之外，已停止采集。")
        try:
            win32api.SetCursorPos(screen)
            landed = win32api.GetCursorPos()
        except pywintypes.error as exc:
            raise ManualCaptureError(
                "Windows 拒绝定位鼠标。请解锁并切回游戏桌面，确认工具与游戏的运行权限相同。"
            ) from exc
        if landed != screen:
            raise ManualCaptureError("系统未能将鼠标移动到地图指定位置。")

    def _position_before_input(self, point):
        # If focus had to be regained after moving, the user may have moved
        # the cursor in the meantime. Position it again before sending input.
        for _ in range(2):
            self._move(point)
            if not self._check_foreground():
                return
        raise ManualCaptureError("定位鼠标时游戏焦点连续变化，请重新采集。")

    def scroll(self, point, ticks):
        """Scroll at client pixels. Negative ticks scroll down; frame() observes the result."""
        self._check_foreground()
        x, y = point
        if not (0 <= x < self._size[0] and 0 <= y < self._size[1]):
            raise ValueError("滚轮坐标必须位于游戏客户区内。")
        if type(ticks) is not int or not 1 <= abs(ticks) <= 12:
            raise ValueError("滚轮档数必须是绝对值在 1 至 12 之间的整数。")
        delta = 120 if ticks > 0 else -120
        for _ in range(abs(ticks)):
            self._position_before_input(point)
            _send_mouse(MOUSEINPUT.WHEEL, delta)
            time.sleep(0.09)
        self._needs_settle = True

    def zoom_in(self):
        """Scroll the foreground map until two settled wheel steps show no scale change."""
        from .zoom import zoom_fraction

        self._check_foreground()
        first = self.frame()
        position = zoom_fraction(first)
        if position is not None and position >= 0.985:
            return first
        previous = self._sample(first)
        unchanged = 0
        for _ in range(32):
            self.scroll((self._size[0] // 2, self._size[1] // 2), 1)
            time.sleep(0.06)
            frame = self.frame()
            sample = self._sample(frame)
            changed = np.count_nonzero(cv2.absdiff(sample, previous) > 5)
            unchanged = unchanged + 1 if changed < sample.size * 0.02 else 0
            position = zoom_fraction(frame)
            if position is not None and position >= 0.985:
                return frame
            if unchanged >= 2:
                if position is None:
                    return frame  # The caller independently verifies the final slider position.
                w, h = self._size
                self.click((round(w * 1166/1920), round(h * 1008/1080)))
                unchanged = 0
            previous = sample
        raise RuntimeError("连续放大后未能确认缩放停止，请检查游戏地图。")

    def click(self, point):
        """Open a map control or marker, then let frame() wait for the UI to settle."""
        self._check_foreground()
        x, y = point
        if not (0 <= x < self._size[0] and 0 <= y < self._size[1]):
            raise ValueError("点击坐标必须位于游戏客户区内。")
        if win32api.GetAsyncKeyState(win32con.VK_LBUTTON) & 0x8000:
            raise RuntimeError("请先松开鼠标左键。")
        self._position_before_input(point)
        _send_mouse(MOUSEINPUT.LEFTDOWN)
        try:
            time.sleep(0.07)
        finally:
            _send_mouse(MOUSEINPUT.LEFTUP)
        self._needs_settle = True

    def drag(self, start_xy, end_xy, *, button="left"):
        self._check_foreground()
        if button not in ("left", "right"):
            raise ValueError("拖图按键必须是 left 或 right。")
        vk, down, up = ((win32con.VK_LBUTTON, MOUSEINPUT.LEFTDOWN, MOUSEINPUT.LEFTUP) if button == "left" else
                        (win32con.VK_RBUTTON, MOUSEINPUT.RIGHTDOWN, MOUSEINPUT.RIGHTUP))
        for x, y in (start_xy, end_xy):
            if not (0 <= x < self._size[0] and 0 <= y < self._size[1]):
                raise ValueError("拖图起止坐标必须位于游戏客户区内。")
        if start_xy == end_xy:
            raise ValueError("拖图起止坐标重合。")
        if win32api.GetAsyncKeyState(vk) & 0x8000:
            raise RuntimeError("请先松开鼠标，再启动地图采集。")
        self._position_before_input(start_xy)
        _send_mouse(down)
        try:
            time.sleep(0.07)
            dx, dy = end_xy[0] - start_xy[0], end_xy[1] - start_xy[1]
            steps = max(8, math.ceil(math.hypot(dx, dy) / 24))
            for step in range(1, steps + 1):
                t = step / steps
                self._move((round(start_xy[0] + t * dx), round(start_xy[1] + t * dy)), held=True)
                time.sleep(0.012)
            # Hold the endpoint still before release to reduce inertial scrolling.
            for _ in range(5):
                self._check_foreground(allow_wait=False)
                time.sleep(0.04)
        except _FocusLost:
            if not self.resume_seconds:
                raise
            # Measure any partial camera movement from the next fresh frame.
        finally:
            _send_mouse(up)
        self._needs_settle = True
