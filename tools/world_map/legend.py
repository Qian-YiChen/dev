"""Read the Chinese adventure-map filter list and learn only labelled, fully visible icons."""

import logging
import re
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .markers import _store_icon

_KNOWN_TYPES = {
    "星脉节点": "star_node",
    "商人": "merchant",
    "奇波对决": "kibo_duel",
    "野外采集建筑": "gathering_building",
    "强敌挑战": "enemy_challenge",
    "地区委托": "regional_commission",
}


def _kind(label):
    if label in _KNOWN_TYPES:
        return _KNOWN_TYPES[label]
    custom = re.fullmatch(r"(目标点|奇波点|采集点)([1-9][0-9]?)", label)
    if custom:
        group = {"目标点": "target", "奇波点": "kibo", "采集点": "gathering"}[custom[1]]
        return f"{group}_pin_{custom[2]}"
    return None


@lru_cache(maxsize=1)
def _ocr_engine():
    from onnxocr.onnx_paddleocr import ONNXPaddleOcr

    return ONNXPaddleOcr(logger=logging.getLogger(__name__), use_openvino=True, use_angle_cls=False)


def _recognize(lines):
    return _ocr_engine().ocr(lines, det=False, cls=False)[0]


def adventure_view(image):
    """Identify the draggable map, its filter panel, a point detail, or an unknown view."""
    if image is None or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 320:
        return "unknown"
    h, w = image.shape[:2]
    def crop(x1, y1, x2, y2):
        return image[round(y1*h/1080):round(y2*h/1080), round(x1*w/1920):round(x2*w/1920)]
    regions = ((90,28,200,66), (1825,631,1876,658), (1745,1018,1853,1052), (1468,48,1534,85), (1513,43,1820,93))
    recognized = _recognize([crop(*rect) for rect in regions])
    if len(recognized) != len(regions):
        return "unknown"
    title, filter_button, world_button, panel_header, point_title = [
        text.replace(" ", "") if confidence >= 0.90 else "" for text, confidence in recognized
    ]
    if panel_header == "筛选":
        return "filter"
    if title != "冒险地图":
        return "unknown"
    if filter_button == "筛选" and world_button == "世界地图":
        return "map"
    if np.mean(crop(1435, 180, 1460, 900).min(axis=2) > 175) > 0.85:
        labels = _recognize([crop(1460, 48, 1560, 90), crop(1460, 110, 1610, 149)])
        if any(conf >= 0.88 and ("标记点" in value or "创建标注" in value) for value, conf in labels):
            return "marker"
    # The detail card shows a dark location bar between two parchment bands.
    if (re.search(r"[\u3400-\u9fff]{2}", point_title)
            and np.mean(crop(1470,121,1880,127).max(axis=2) < 132) > 0.60
            and np.mean(crop(1470,152,1880,158).min(axis=2) > 181) > 0.80):
        return "detail"
    return "unknown"


def is_adventure_map(image):
    return adventure_view(image) == "map"


def _extract_icon(region):
    # The filter paints these icons on a near-white rounded row. Ignore the row
    # corners and retain the filled shape inside the icon outline as a mask.
    h, w = region.shape[:2]
    y, x = np.ogrid[:h, :w]
    inside = ((x - (w - 1) / 2) / (0.53 * w)) ** 2 + ((y - (h - 1) / 2) / (0.53 * h)) ** 2 < 1
    ink = ((region.min(axis=2) < 215) & inside).astype(np.uint8)
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(ink)
    for contour in contours:
        if cv2.contourArea(contour) >= max(2, h * w * 0.004):
            cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    xx, yy, ww, hh = cv2.boundingRect(mask)
    if ww < w * 0.25 or hh < h * 0.25 or np.count_nonzero(mask) < 15:
        return None
    rgba = np.dstack((region, mask))
    return rgba[yy:yy + hh, xx:xx + ww].copy()


@dataclass(frozen=True)
class FilterRow:
    kind: str
    label: str
    y: int
    checked: bool | None
    icon: np.ndarray


def read_filter_rows(image, *, require_state=True, all_rows=False):
    """Read complete labelled rows and the actual orange/gray dotted line for each."""
    h, w = image.shape[:2]
    sx, sy = w / 1920, h / 1080
    if min(sx, sy) < 0.45:
        raise ValueError("截图过小，无法可靠地读取筛选页")

    def rect(x1, y1, x2, y2):
        return image[round(y1 * sy):round(y2 * sy), round(x1 * sx):round(x2 * sx)]

    # Enabled rows have a white card, disabled ones show parchment. Both have
    # a dense horizontal dotted rule; detect its texture before reading its hue.
    y0 = round(165 * sy)
    strip = rect(1695, 165, 1815, 926)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.int16)
    gap = max(1, round(sx))
    stripe = np.abs(gray[:, gap:] - gray[:, :-gap]).mean(axis=1)
    edges = np.diff(np.r_[0, stripe >= 12, 0].astype(np.int16))
    bounds = zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=False)
    centers = [(y0 + a + int(np.argmax(stripe[a:b]))) / sy for a, b in bounds if b - a <= max(1, 6 * sy)]
    centers = [center for center in centers if 188 <= center <= 902]
    dotted = list(centers)
    if not require_state:
        white = ((rect(1533,165,1540,926).min(axis=2) >= 240).mean(axis=1) > 0.6).astype(np.uint8)
        white = cv2.morphologyEx(white[:, None], cv2.MORPH_CLOSE, np.ones((max(2, round(7*sy)), 1), np.uint8)).ravel()
        edges = np.diff(np.r_[0, white, 0].astype(np.int16))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
            cy = (y0 + (a+b)//2) / sy
            if 40*sy <= b-a <= 54*sy and all(abs(cy-d) > 5 for d in dotted):
                centers.append(cy)
        centers.sort()
    lines = [rect(1468, 48, 1534, 85)]
    rows = []
    for center in centers:
        line = rect(1539, center - 14, 1765, center + 14)
        upper = line[:max(1, round(10 * sy))]
        lower = line[round(18 * sy):]
        ink = np.nonzero((np.vstack((upper, lower)).max(axis=2) < 150).any(axis=0))[0]
        if len(ink) < 4 or ink[0] > 12 * sx:
            if all_rows:
                raise ValueError("有完整筛选行无法读取名称，不能确认全部筛选已关闭。")
            continue
        lines.append(line[:, max(0, ink[0] - 2):ink[-1] + 4])
        rule = cv2.cvtColor(rect(1695, center - 2, 1815, center + 3), cv2.COLOR_BGR2HSV)
        orange = (rule[:, :, 0] < 32) & (rule[:, :, 1] >= 110)
        saturated = np.count_nonzero(orange)
        if center not in dotted:
            checked = None
        elif saturated >= max(4, round(10*sx)):
            checked = True
        elif np.percentile(rule[:, :, 1], 97) < 85:
            checked = False
        else:
            checked = None
        rows.append((round(center*sy), checked, rect(1499, center - 19, 1537, center + 20)))
    (header, header_score), *labels = _recognize(lines)
    if header != "筛选" or header_score < 0.92:
        raise ValueError("未确认中文「筛选」页，请检查当前界面和游戏语言")
    if len(centers) < 2:
        raise ValueError("没有识别到完整的地图筛选列表，请打开地图右侧的「筛选」")
    if all_rows and any(not 59 <= b-a <= 69 for a, b in zip(centers, centers[1:], strict=False)):
        raise ValueError("筛选行间距不连续，无法逐行核对全部开关。")
    verified = []
    for (cy, checked, icon_area), (label, score), line in zip(rows, labels, lines[1:], strict=True):
        label = label.replace(" ", "")
        if all_rows and label and checked is not None and score < 0.94:
            # Short labels may meet the OCR crop edge. Require agreement with
            # a second, padded reading before accepting the higher confidence.
            pad = max(1, round(2*sx))
            padded = cv2.copyMakeBorder(line, 0, 0, pad, pad, cv2.BORDER_REPLICATE)
            (confirmed, confidence), = _recognize([padded])
            if confirmed.replace(" ", "") == label:
                score = max(score, confidence)
        kind = _kind(label)
        if all_rows:
            if not label or score < 0.94 or checked is None:
                raise ValueError(f"筛选行「{label}」的名称或勾选状态不清楚。")
            kind = kind or label
        if kind and score >= 0.94 and (checked is not None or not require_state):
            verified.append(FilterRow(kind, label, cy, checked, icon_area))
    if all_rows and len({row.label for row in verified}) != len(verified):
        raise ValueError("同一页有重名筛选行，不能可靠核对滚动位置。")
    return verified


def select_all_checked(image):
    """Read the fixed 全选标记点 control. Only its filled orange checked state permits a click."""
    h, w = image.shape[:2]

    def area(x1, y1, x2, y2):
        return image[round(y1*h/1080):round(y2*h/1080), round(x1*w/1920):round(x2*w/1920)]

    (title, score), = _recognize([area(1490, 113, 1630, 145)])
    if title.replace(" ", "") != "全选标记点" or score < 0.92:
        return None
    indicator = area(1843, 114, 1874, 144)
    hsv = cv2.cvtColor(indicator, cv2.COLOR_BGR2HSV)
    orange = (hsv[:, :, 0] >= 6) & (hsv[:, :, 0] <= 29) & (hsv[:, :, 1] > 118) & (hsv[:, :, 2] > 149)
    white = indicator.min(axis=2) >= 225
    if orange.mean() > 0.22 and white.mean() > 0.025:
        return True
    if orange.mean() < 0.04:
        return False
    return None


def read_legend(image, catalog_dir):
    """Return types written to a local catalogue, requiring verified page and row labels."""
    mentioned = []
    for row in read_filter_rows(image, require_state=False):
        icon = _extract_icon(row.icon)
        if icon is not None:
            _store_icon(icon, catalog_dir, row.kind, row.label, name="legend")
            mentioned.append(row.kind)
    if not mentioned:
        raise ValueError("图例中没有同时通过名称和图形校验的已知类别")
    return mentioned
