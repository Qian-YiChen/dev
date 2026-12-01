"""Locate an example on a fresh map frame before inspecting its in-game detail."""

from pathlib import Path

import cv2
import numpy as np

from .capture import GameMapWindow
from .legend import is_adventure_map
from .mask import map_content_mask


def locate(frame, example):
    valid = map_content_mask(frame.shape)
    x, y, w, h = cv2.boundingRect(valid.astype(np.uint8))
    # A probe may center a visible landmark just below the export crop.
    # Stay above the bottom rail where off-screen tracking badges are pinned.
    h = max(h, round(frame.shape[0] * 0.87) - y)
    roi = frame[y:y + h, x:x + w, :3]
    if min(example.shape[:2]) < 8 or example.shape[0] > h or example.shape[1] > w:
        raise ValueError("图标样本尺寸与地图中心区域不符。")
    scores = cv2.matchTemplate(roi, example, cv2.TM_CCOEFF_NORMED)
    _, score, _, (mx, my) = cv2.minMaxLoc(scores)
    if score < 0.80:
        raise ValueError(f"当前地图中心区域未找到样本，最高匹配分 {score:.3f}。")
    return x + mx + example.shape[1] // 2, y + my + example.shape[0] // 2, score


def inspect_template(source: Path, box, out: Path, *, maximum=False):
    from src.config import make_bottom_left_black

    from .__main__ import write_json, write_png

    reference = cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_COLOR)
    x, y, w, h = box
    if reference is None or min(x, y) < 0 or min(w, h) < 8 or x + w > reference.shape[1] or y + h > reference.shape[0]:
        raise ValueError("样本框超出参考截图。")
    example = reference[y:y+h, x:x+w]
    with GameMapWindow(resume_seconds=45) as game:
        frame = game.frame()
        if not is_adventure_map(frame):
            raise ValueError("请先关闭侧栏，回到冒险地图。")
        cx, cy, _ = locate(frame, example)
        if maximum:
            center = frame.shape[1] // 2, frame.shape[0] // 2
            if abs(cx - center[0]) + abs(cy - center[1]) > 40:
                game.drag((cx, cy), center)
                game.frame()
            frame = game.zoom_in()
        out.mkdir(parents=True, exist_ok=True)
        write_png(out / "before.png", make_bottom_left_black(frame.copy()))
        cx, cy, score = locate(frame, example)
        write_json(out / "location.json", {"x": cx, "y": cy, "box_width": w, "box_height": h, "score": score})
        game.click((cx, cy))
        write_png(out / "detail.png", make_bottom_left_black(game.frame().copy()))
    return 0
