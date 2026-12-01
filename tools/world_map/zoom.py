"""Read the four-facet handle on the adventure map zoom slider."""

import cv2
import numpy as np

# Offsets and grayscale levels measured inside the opaque handle at 1920x1080.
# The two upper facets are brighter than the corresponding lower ones. Sampling
# the dark shoulders as well distinguishes the handle from map text over the rail.
_HANDLE_SAMPLES = np.asarray(
    (
        (-4, -2, 248),
        (4, -2, 210),
        (-6, -1, 238),
        (6, -1, 192),
        (-4, 0, 217),
        (4, 0, 167),
        (0, -6, 236),
        (0, -8, 231),
        (0, 6, 199),
        (0, 8, 199),
        (-4, -6, 79),
        (4, -6, 66),
        (-4, 6, 63),
        (4, 6, 63),
        (-7, -4, 74),
        (7, -4, 72),
        (-7, 4, 71),
        (7, 4, 70),
    ),
    dtype=np.int16,
)


def zoom_fraction(frame):
    """Return a verified slider position in [0, 1], or None for an ambiguous frame."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 320:
        return None
    height, width = frame.shape[:2]
    sx, sy = width / 1920, height / 1080
    left, top, right, bottom = 775, 988, 1143, 1027
    roi = frame[round(top * sy) : round(bottom * sy), round(left * sx) : round(right * sx)]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if gray.shape != (bottom - top, right - left):
        gray = cv2.resize(gray, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)
    gray = gray.astype(np.int16)
    xs = np.arange(786, 1132)
    dx, dy, expected = _HANDLE_SAMPLES.T
    columns = xs[None, :] - left + dx[:, None]
    errors = []
    for center_y in (1007, 1008, 1009):
        sample = gray[center_y - top + dy[:, None], columns]
        errors.append(np.abs(sample - expected[:, None]).mean(axis=0))
    scores = np.min(errors, axis=0)
    best = int(np.argmin(scores))
    others = np.abs(xs - xs[best]) >= 6
    if scores[best] > 34 or scores[others].min() - scores[best] < 9:
        return None
    return float(np.clip((xs[best] - 794) / (1126 - 794), 0, 1))


def require_maximum(frame):
    fraction = zoom_fraction(frame)
    if fraction is None:
        raise RuntimeError("未能唯一辨认缩放滑块的菱形指示器，已停止本轮最大缩放采集。")
    if fraction < 0.985:
        raise RuntimeError(f"缩放滑块的实测位置为 {fraction:.1%}，尚未到达最右端。")
    return fraction
