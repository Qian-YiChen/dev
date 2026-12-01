"""Measure map displacement from reversible foreground mouse gestures."""

from dataclasses import dataclass

import cv2
import numpy as np

from .mask import map_content_mask
from .stitch import RegistrationError, estimate_offset_precise


class PanDetectionError(RuntimeError):
    """A mouse gesture could not establish a repeatable, reversible map pan."""


@dataclass(frozen=True)
class PanCalibration:
    button: str
    x_gain: float
    y_gain: float

    def drag(self, game, viewport, dx, dy, *, offset_x=0, offset_y=0):
        """Request a camera movement using the observed axis signs and gains."""
        wx, wy = viewport.right - viewport.left, viewport.bottom - viewport.top
        sx = round(np.clip(dx / self.x_gain, -0.72 * wx, 0.72 * wx))
        sy = round(np.clip(dy / self.y_gain, -0.72 * wy, 0.72 * wy))
        game.drag(*viewport.drag_points(sx, sy, offset_x=offset_x, offset_y=offset_y), button=self.button)


def _displacement(reference, current, axis, distance, valid):
    # The estimated mouse sign is only the first search direction. A reversed
    # camera must be measured before its gestures can be corrected.
    error = None
    for step in (distance, -distance):
        expected = (step, 0) if axis == 0 else (0, step)
        try:
            return estimate_offset_precise(reference, current, expected, before_mask=valid, after_mask=valid)
        except RegistrationError as exc:
            error = exc
    raise PanDetectionError("拖动前后找不到同一片稳定地形") from error


def _points(anchor, axis, distance):
    x, y = anchor
    return anchor, (x - distance, y) if axis == 0 else (x, y - distance)


def _anchor(frame):
    # Start the test on plain terrain away from the player icon, roads and labels.
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
    radius = max(5, min(20, height // 60))
    choices = []
    for fy in (0.44, 0.52, 0.60):
        for fx in (0.42, 0.51, 0.59):
            x, y = round(width * fx), round(height * fy)
            patch = gray[y - radius:y + radius, x - radius:x + radius]
            mean = float(patch.mean())
            score = float(patch.std()) + (100 if mean < 40 or mean > 224 else 0)
            choices.append((score, x, y))
    _, x, y = min(choices)
    return x, y


def detect_pan(game, frame, write_debug=None, *, mask_factory=map_content_mask):
    """Calibrate the mouse on both axes and verify return to the supplied frame.

    write_debug(label, frame) may record native before/after/restored client frames.
    Gains describe map displacement divided by the opposite mouse displacement.
    """
    height, width = frame.shape[:2]
    valid = mask_factory(frame.shape, frame=frame)
    x, y, w, h = cv2.boundingRect(valid.astype(np.uint8))
    box = np.s_[y:y + h, x:x + w, :3]
    if min(h, w) < 80:
        raise PanDetectionError("地图有效视口太小，无法校准拖动")
    reference = frame[box]
    usable = valid[y:y + h, x:x + w]
    anchor = _anchor(frame)
    if write_debug:
        write_debug("pan-origin", frame)

    def observe(label, axis, distance):
        fresh = game.frame()
        if fresh.shape[:2] != (height, width):
            raise PanDetectionError("校准时游戏窗口尺寸发生变化")
        if write_debug:
            write_debug(label, fresh)
        return _displacement(reference, fresh[box], axis, distance, usable)

    def axis_gain(button, axis):
        size = (width, height)[axis]
        amount = max(18, min(120, round(size * 0.09)))
        for distance in (amount, -amount):
            label = f"pan-{button}-{'xy'[axis]}-{distance}"
            start, end = _points(anchor, axis, distance)
            game.drag(start, end, button=button)
            try:
                offset = observe(label, axis, distance)
            except PanDetectionError as exc:
                # A changed view is not evidence of zero movement. Attempt to
                # undo this exact gesture before testing another direction.
                game.drag(end, start, button=button)
                recovered = observe(label + "-undo", axis, distance)
                if max(map(abs, recovered)) > 2:
                    raise PanDetectionError("拖动后地形无法配准，反向拖动也未回到起点") from exc
                continue
            if max(map(abs, offset)) < 0.65:
                # At a hard edge this direction can legitimately be stationary.
                continue
            game.drag(end, start, button=button)
            restored = observe(label + "-return", axis, distance)
            reverse_gain = (offset[axis] - restored[axis]) / distance
            if abs(restored[1 - axis]) > 2:
                raise PanDetectionError("反向拖动后仍有垂直于手势方向的偏移，无法确认起点")
            # A first stroke can clip against a camera limit. Use the observed
            # return gain to make one measured correction in each of two frames.
            for attempt in range(2):
                if abs(restored[axis]) < 0.65 or abs(reverse_gain) < 0.12:
                    break
                correction = round(np.clip(-restored[axis] / reverse_gain, -amount, amount))
                if not correction:
                    break
                game.drag(*_points(anchor, axis, correction), button=button)
                restored = observe(f"{label}-correct-{attempt}", axis, distance)
            if max(map(abs, restored)) > 2:
                raise PanDetectionError("反向拖动未回到原画面，已停止输入校准")
            gain = offset[axis] / distance
            if (abs(offset[1 - axis]) <= 3 and abs(offset[axis]) >= 5 and 0.12 <= abs(gain) <= 5
                    and abs(reverse_gain - gain) <= max(0.06, abs(gain) * 0.20)):
                return (gain + reverse_gain) / 2
        return None

    inverted = None
    for button in ("left", "right"):
        gx = axis_gain(button, 0)
        if gx is None:
            continue
        gy = axis_gain(button, 1)
        if gy is None:
            continue
        calibration = PanCalibration(button, gx, gy)
        if gx > 0 and gy > 0:
            return calibration
        if inverted is None:
            inverted = calibration
    if inverted is not None:
        return inverted
    raise PanDetectionError("左右键都未测得可往返的横向及纵向地图位移，请保持冒险地图和地形可见")
