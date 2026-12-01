"""Enable the labelled node layer for a capture and restore the player's selection."""

from contextlib import contextmanager

import cv2
import numpy as np

from .legend import adventure_view, read_filter_rows
from .markers import save_example
from .mask import map_content_mask
from .teleport import changed_icons, node_template_mask, teleport_action_text


def learn_from_files(off_path, on_path, detail_path, point, catalog):
    def read(path):
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取 {path}")
        return image

    off, on = read(off_path), read(on_path)
    if _checked(off) or not _checked(on):
        raise ValueError("需要同一机位先取消勾选、再勾选星脉节点的两张筛选页截图。")
    action = teleport_action_text(read(detail_path))
    if not action:
        raise ValueError("点位详情缺少传送或解锁状态。")
    valid = map_content_mask(on.shape)
    valid[:, round(on.shape[1] * 0.735):] = False
    boxes = changed_icons(on, off, valid)
    px, py = point
    hits = [(x, y, w, h) for x, y, w, h in boxes if x <= px < x+w and y <= py < y+h]
    if len(hits) != 1:
        raise ValueError("选中的坐标未对应唯一的开关差分图标。")
    box = hits[0]
    return save_example(on, catalog, "star_node", "星脉节点", box, coverage=valid, detail_image=detail_path,
                        source_name=on_path.name, icon_mask=node_template_mask(on, off, box))


def _point(frame, x, y):
    return round(frame.shape[1] * x / 1920), round(frame.shape[0] * y / 1080)


def _star_row(page):
    rows = [row for row in read_filter_rows(page) if row.kind == "star_node"]
    if len(rows) != 1:
        raise ValueError("未核实唯一的「星脉节点」筛选行。")
    return rows[0]


def _checked(page):
    return _star_row(page).checked


def _open(game, frame):
    if adventure_view(frame) != "map":
        raise RuntimeError("需要先返回可拖动的冒险地图，才能打开筛选。")
    game.click(_point(frame, 1850, 614))
    page = game.frame()
    if adventure_view(page) != "filter":
        raise RuntimeError("打开筛选后未识别到筛选侧栏。")
    return _find_star_page(game, page)


def _find_star_page(game, page):
    for attempt in range(6):
        if any(row.kind == "star_node" for row in read_filter_rows(page)):
            return page
        if attempt < 5:
            game.scroll(_point(page, 1690, 650), 12)
            page = game.frame()
    raise RuntimeError("未能定位星脉节点筛选行。")


def _toggle(game, page, target):
    row = _star_row(page)
    if row.checked == target:
        return page
    game.click((_point(page, 1864, 0)[0], row.y))
    page = game.frame()
    if _checked(page) != target:
        raise RuntimeError("星脉节点筛选状态未按预期切换。")
    return page


def _close(game, page):
    # Dismiss via the exposed map left of the sidebar. All actions, including
    # teleport, are on the right-hand card and stay outside these coordinates.
    for x, y in ((820, 580), (775, 430)):
        state = adventure_view(page)
        if state == "map":
            return page
        if state not in ("filter", "detail", "marker"):
            raise RuntimeError("无法确认当前是地图侧栏，已停止关闭操作。")
        game.click(_point(page, x, y))
        page = game.frame()
    if adventure_view(page) != "map":
        raise RuntimeError("未能确认侧栏已经关闭，无法开始拖图。")
    return page


@contextmanager
def visible_nodes(game, frame, catalog, directory):
    from src.config import make_bottom_left_black

    from .__main__ import write_png

    original = None
    needs_restore = False
    try:
        page = _open(game, frame)
        original = _checked(page)
        if not any((catalog / "star_node").glob("*.json")):
            needs_restore = True
            hidden = _toggle(game, page, False) if original else page
            visible = _toggle(game, hidden, True)
            needs_restore = not original
            mask = map_content_mask(visible.shape)
            mask[:, round(mask.shape[1] * 0.735):] = False
            write_png(directory / "node-filter-off.png", make_bottom_left_black(hidden.copy()))
            write_png(directory / "node-filter-on.png", make_bottom_left_black(visible.copy()))
            boxes = changed_icons(visible, hidden, mask)
        else:
            needs_restore = not original
            visible = page if original else _toggle(game, page, True)
            boxes = []
        frame = _close(game, visible)
        for x, y, w, h in boxes[:3]:
            # Verify the landmark again after dismissing the filter panel.
            from .probe import locate

            try:
                cx, cy, _ = locate(frame, visible[y:y+h, x:x+w])
            except ValueError:
                continue
            game.click((cx, cy))
            detail = game.frame()
            state = adventure_view(detail)
            if state == "map":
                frame = detail
                continue
            if state != "detail":
                raise RuntimeError("选中图标后未能确认点位详情，已停止校准。")
            action = teleport_action_text(detail)
            reopened = _close(game, detail)
            if action:
                evidence = directory / "node-detail.png"
                write_png(evidence, make_bottom_left_black(detail.copy()))
                save_example(frame, catalog, "star_node", "星脉节点",
                             (cx - w // 2, cy - h // 2, w, h), coverage=map_content_mask(frame.shape),
                             detail_image=evidence, source_name="live_map",
                             icon_mask=node_template_mask(visible, hidden, (x, y, w, h)))
            frame = reopened
            if action:
                break
        yield frame
    finally:
        page = game.frame()
        state = adventure_view(page)
        if state == "detail":
            page = _close(game, page)
            state = "map"
        if needs_restore:
            if state == "map":
                page = _open(game, page)
            elif state == "filter":
                page = _find_star_page(game, page)
            else:
                raise RuntimeError("需要返回冒险地图才能核实并恢复原星脉节点筛选设置。")
            page = _toggle(game, page, original)
            _close(game, page)
        elif state == "filter":
            _close(game, page)
