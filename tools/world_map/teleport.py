"""Learn point locations from the star-node filter and read a clicked point's action."""

import re

import cv2
import numpy as np

from .legend import _ocr_engine
from .mask import map_content_mask
from .stitch import RegistrationError, estimate_offset_precise


def _aligned(reference, image, mask):
    dx, dy = estimate_offset_precise(reference, image, (0, 0), before_mask=mask, after_mask=mask)
    height, width = mask.shape
    if max(abs(dx), abs(dy)) > max(3, 7 * height / 1080):
        raise RegistrationError("开关点位筛选时地图位置发生变化，请在同一机位重新截图。")
    transform = np.float32([[1, 0, dx], [0, 1, dy]])
    image = cv2.warpAffine(image, transform, (width, height), flags=cv2.INTER_LINEAR)
    valid = cv2.warpAffine(mask.astype(np.uint8), transform, (width, height), flags=cv2.INTER_NEAREST)
    return image, valid.astype(bool)


def _filter_map_area(mask):
    # The open filter covers the right side; its animated left edge shifts a few pixels.
    valid = mask.astype(bool, copy=True)
    valid[:, round(valid.shape[1] * 0.725) :] = False
    return valid


def node_template_mask(visible, hidden, box):
    """Extract an opaque node silhouette in box-local pixels from a verified filter pair."""
    x, y, w, h = map(int, box)
    allowed = _filter_map_area(map_content_mask(visible.shape))
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > allowed.shape[1] or y + h > allowed.shape[0]:
        raise ValueError("节点模板框越出画面。")
    roi = np.s_[y : y + h, x : x + w]
    hidden, overlap = _aligned(visible, hidden, allowed)
    if not (allowed[roi] & overlap[roi]).all():
        raise ValueError("节点模板框必须完全处于地图有效区内。")
    difference = cv2.absdiff(visible[roi], hidden[roi]).max(axis=2)
    changes = cv2.morphologyEx((difference >= 16).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(changes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("开关筛选后模板框内没有可分离的节点图形。")
    main_contour = max(contours, key=cv2.contourArea)
    if not 0.16 <= cv2.contourArea(main_contour) / (w * h) <= 0.95:
        raise ValueError("节点图案面积与模板框不符。")
    alpha = np.zeros((h, w), np.uint8)
    cv2.drawContours(alpha, [main_contour], -1, 255, cv2.FILLED)
    return alpha


def changed_icons(visible, hidden, mask, restored=None):
    """Find native-pixel (x, y, width, height) candidates toggled by one map filter.

    All inputs show the same camera position. When supplied, the restored frame
    must show the original icon again. A failed registration raises RegistrationError.
    """
    if mask.shape != visible.shape[:2] or mask.dtype not in (np.bool_, np.uint8):
        raise ValueError("点位比较需要与地图同宽高的有效区蒙版。")
    mask = _filter_map_area(mask)
    hidden, hidden_valid = _aligned(visible, hidden, mask)
    valid = mask & hidden_valid
    if restored is not None:
        restored, restored_valid = _aligned(visible, restored, mask)
        valid &= restored_valid
    visible = cv2.GaussianBlur(visible, (3, 3), 0.7)
    hidden = cv2.GaussianBlur(hidden, (3, 3), 0.7)
    difference = cv2.absdiff(visible, hidden).max(axis=2)
    changed = difference >= 24
    if restored is not None:
        restored = cv2.GaussianBlur(restored, (3, 3), 0.7)
        restored_difference = cv2.absdiff(restored, hidden).max(axis=2)
        cycle_error = cv2.absdiff(restored, visible).max(axis=2)
        strength = np.minimum(difference, restored_difference)
        changed &= (restored_difference >= 24) & (cycle_error <= np.maximum(12, strength * 0.5))
    scale = min(mask.shape[1] / 1920, mask.shape[0] / 1080)
    kernel = max(1, round(scale * 2)) * 2 + 1
    footprint = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    changed = cv2.morphologyEx((changed & valid).astype(np.uint8), cv2.MORPH_CLOSE, footprint)
    changed[~valid] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(changed)
    visible_edges = cv2.Canny(cv2.cvtColor(visible, cv2.COLOR_BGR2GRAY), 38, 92)
    hidden_edges = cv2.Canny(cv2.cvtColor(hidden, cv2.COLOR_BGR2GRAY), 38, 92)
    new_edges = (visible_edges > 0) & (cv2.dilate(hidden_edges, footprint) == 0)
    near_edges = cv2.dilate(visible_edges, footprint) > 0
    boxes = []
    for label in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[label])
        if not (14 * scale <= min(w, h) and max(w, h) <= 87 * scale and 0.48 <= w / h <= 1.9):
            continue
        if area < max(16, 105 * scale**2, 0.24 * w * h):
            continue
        pad = max(1, round(2 * scale))
        x1, y1 = x - pad, y - pad
        x2, y2 = x + w + pad, y + h + pad
        if min(x1, y1) < 0 or x2 > mask.shape[1] or y2 > mask.shape[0] or not valid[y1:y2, x1:x2].all():
            continue
        region = np.s_[y1:y2, x1:x2]
        component = (labels[region] == label).astype(np.uint8)
        outline = (component > 0) & (cv2.erode(component, footprint) == 0)
        # Moving fog creates soft or sprawling differences. A UI badge adds
        # compact, sharp edges and its silhouette follows the changed pixels.
        if np.count_nonzero(new_edges[region] & (component > 0)) < max(5, (w + h) * 0.23):
            continue
        if np.count_nonzero(outline & near_edges[region]) < np.count_nonzero(outline) * 0.3:
            continue
        boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


_TELEPORT_BUTTON = re.compile(r"(?:立即|快速|前往|确认|点击)?传送(?:至此|到此)?")
_LOCKED = re.compile(r"(?:未|尚未|还未|尚未被)(?:解锁|激活|开启)|(?:解锁|激活)后(?:方可|才可|可)传送")


def teleport_action_text(detail):
    """Return the original Chinese action/locked OCR text, or an empty string."""
    if detail is None or detail.ndim != 3 or detail.shape[2] != 3 or min(detail.shape[:2]) < 160:
        return ""
    h, w = detail.shape[:2]
    right_panel = detail[:, round(w * 0.65) :]
    (lines,) = _ocr_engine().ocr(right_panel, det=True, rec=True, cls=False)
    actions = []
    locked = []
    star_heading = False
    for box, (text, confidence) in lines:
        if confidence < 0.88:
            continue
        compact = re.sub(r"\s+", "", text)
        y = np.asarray(box, dtype=float)[:, 1].mean() / h
        if y < 0.45 and "星脉节点" in compact:
            star_heading = True
        if y > 0.64 and _TELEPORT_BUTTON.fullmatch(compact):
            actions.append(text)
        if _LOCKED.search(compact):
            locked.append((y, text))
    for y, text in locked:
        if y > 0.64 or star_heading:
            return text
    return actions[0] if actions else ""
