"""Temporarily enable verified game landmark filters, then restore the player's choices."""

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import sleep

import numpy as np

from .legend import is_adventure_map, read_filter_rows, select_all_checked
from .node_filter import _close, _point

LANDMARKS = ("merchant", "kibo_duel", "gathering_building", "enemy_challenge", "regional_commission")


def _all_rows(page):
    return read_filter_rows(page, all_rows=True)


def _read_page(game, page=None):
    # The map background settles before the sliding filter panel. Keep the
    # pointer still and let the same page finish rendering before judging it.
    if page is None:
        page = game.frame()
    for attempt in range(4):
        try:
            return page, _all_rows(page)
        except ValueError:
            if attempt == 3:
                raise
            sleep(0.2)
            page = game.frame()


def _same_rows(first, second, height):
    tolerance = max(1, round(2*height/1080))
    return len(first) == len(second) and all(a.label == b.label and abs(a.y-b.y) <= tolerance
                                              for a, b in zip(first, second, strict=True))


def _bottom_clipped(page, rows):
    # A stationary scrollbar alone cannot prove the end. A partially visible
    # next label at the bottom is positive evidence of an unverified row.
    h, w = page.shape[:2]
    center = rows[-1].y + round(64*h/1080)
    top = max(rows[-1].y+round(22*h/1080), center-round(13*h/1080))
    bottom = min(round(926*h/1080), center+round(13*h/1080))
    if bottom <= top:
        return False
    name = page[top:bottom, round(1540*w/1920):round(1612*w/1920)]
    return np.count_nonzero(name.max(axis=2) < 158) >= max(3, round(8*w*h/(1920*1080)))


def _verified_top(game, page):
    page, rows = _read_page(game, page)
    for _ in range(18):
        game.scroll(_point(page, 1690, 650), 10)
        current, new = _read_page(game)
        if _same_rows(rows, new, current.shape[0]):
            if new[0].kind != "star_node" or abs(new[0].y/current.shape[0] - 215/1080) > 0.008:
                raise RuntimeError("未核实筛选列表首行与顶端，无法确认全量筛选。")
            return current, new
        page, rows = current, new
    raise RuntimeError("未能滚动到筛选列表顶端。")


def _overlapping_pages(before, after):
    first, second = [r.label for r in before], [r.label for r in after]
    return any(first[-n:] == second[:n] for n in range(1, min(len(first), len(second))+1))


def _verify_cleared(game, page, rows, expected):
    """Read the whole list again after the final toggle, without changing any rows."""
    verified = set()
    for _ in range(80):
        if any(row.checked is not False for row in rows):
            raise RuntimeError("复核时发现仍有开启或状态不明的筛选项。")
        verified.update(r.label for r in rows)
        if rows[0].kind == "star_node" and abs(rows[0].y/page.shape[0]-215/1080) <= 0.008:
            if verified != expected:
                raise RuntimeError("复核筛选列表与清空时的条目不一致。")
            return page
        game.scroll(_point(page, 1690, 650), 2)
        current, new = _read_page(game)
        if _same_rows(rows, new, current.shape[0]) or not _overlapping_pages(new, rows):
            raise RuntimeError("复核滚动未到达已确认的上一页筛选。")
        page, rows = current, new
    raise RuntimeError("未能完成所有筛选的二次复核。")


def clean_filters(game, frame, *, report=None):
    """Turn off and verify every filter, including unknown and custom rows; return the plain map frame."""
    report = {} if report is None else report
    report.update(all_off=False, checked_rows=[], disabled=[], master_cleared=False, visible=[])
    page, rows = _verified_top(game, _open_panel(game, frame))
    if select_all_checked(page) is True and all(row.checked is True for row in rows):
        previous = rows
        game.click(_point(page, 1860, 128))
        page, rows = _read_page(game)
        if (select_all_checked(page) is not False or not _same_rows(previous, rows, page.shape[0])
                or any(row.checked is not False for row in rows)):
            raise RuntimeError("未核实「全选标记点」已清空，请检查筛选侧栏。")
        report["master_cleared"] = True
        report["disabled"].extend(row.label for row in previous)

    seen = set()
    moved, stationary = False, 0
    for _ in range(80):
        while active := next((r for r in rows if r.checked is True), None):
            before = rows
            game.click((_point(page, 1864, 0)[0], active.y))
            page, rows = _read_page(game)
            if not _same_rows(before, rows, page.shape[0]) or not any(
                r.label == active.label and r.checked is False for r in rows
            ):
                raise RuntimeError(f"未确认「{active.label}」筛选已经关闭。")
            if any(r.checked is True and old.checked is False for old, r in zip(before, rows, strict=True)):
                raise RuntimeError("关闭一项筛选时其他项变成开启，已停止操作。")
            report["disabled"].append(active.label)
        for row in rows:
            if row.checked is not False:
                raise RuntimeError(f"未确认「{row.label}」筛选已经关闭。")
            if row.label not in seen:
                seen.add(row.label)
                report["checked_rows"].append(row.label)
        game.scroll(_point(page, 1690, 650), -2 if not stationary else -4)
        current, new = _read_page(game)
        if _same_rows(rows, new, current.shape[0]):
            stationary += 1
            if stationary >= 2:
                if _bottom_clipped(current, new) or (not moved and len(seen) >= 11):
                    raise RuntimeError("筛选列表可能尚有未核对的行，未确认已到达末尾。")
                if any(row.checked is not False for row in new):
                    raise RuntimeError("列表末页出现未经确认的勾选项。")
                current = _verify_cleared(game, current, new, seen)
                result = _close(game, current)
                report["all_off"] = True
                return result
        else:
            if not _overlapping_pages(rows, new):
                raise RuntimeError("滚动后两页筛选行没有连续重叠，可能漏行，已停止采图。")
            stationary, moved = 0, True
        page, rows = current, new
    raise RuntimeError("未能确认筛选列表已完整遍历，未开始采图。")


def landmark_kinds(catalog):
    """Only main-game categories with a locally verified legend icon are eligible."""
    return tuple(kind for kind in LANDMARKS if (Path(catalog) / kind / "legend.png").is_file())


def _signature(rows):
    return tuple((row.kind, row.y) for row in rows)


def _top(game, page):
    rows = read_filter_rows(page)
    for _ in range(10):
        if any(row.kind == "star_node" for row in rows):
            break
        game.scroll(_point(page, 1690, 650), 12)
        page = game.frame()
        new_rows = read_filter_rows(page)
        if _signature(rows) == _signature(new_rows):
            return page, new_rows
        rows = new_rows
    return page, rows


def _open_panel(game, frame):
    if not is_adventure_map(frame):
        raise RuntimeError("请返回冒险地图以调整地标筛选。")
    game.click(_point(frame, 1850, 614))
    page = game.frame()
    if is_adventure_map(page):
        # A first click following a focus switch can only activate the window.
        # Confirm the original map controls are still visible before clicking again.
        sleep(0.2)
        page = game.frame()
        if is_adventure_map(page):
            game.click(_point(page, 1850, 614))
            page = game.frame()
    return page


def _apply(game, page, goals, *, changed=None):
    pending = set(goals)
    page, rows = _top(game, page)
    for _ in range(12):
        counts = Counter(row.kind for row in rows)
        for kind in sorted(pending.intersection(row.kind for row in rows)):
            matches = [row for row in rows if row.kind == kind]
            if counts[kind] != 1 or len(matches) != 1:
                continue
            row = matches[0]
            target = goals[kind]
            if row.checked != target:
                if changed is not None:
                    # If a click succeeds but its confirmation frame fails, the
                    # finally block can still find and restore the original state.
                    changed.setdefault(kind, row.checked)
                game.click((_point(page, 1864, 0)[0], row.y))
                page = game.frame()
                rows = read_filter_rows(page)
                matches = [r for r in rows if r.kind == kind]
                if len(matches) != 1 or matches[0].checked != target:
                    raise RuntimeError(f"未确认「{row.label}」筛选的切换结果。")
            pending.remove(kind)
        if not pending:
            break
        game.scroll(_point(page, 1690, 650), -4)
        page = game.frame()
        new_rows = read_filter_rows(page)
        if _signature(rows) == _signature(new_rows):
            break
        rows = new_rows
    return page, pending


@contextmanager
def visible_landmarks(game, frame, catalog, *, kinds=None, report=None):
    """Yield a map frame with requested official layers visible; restore touched rows on exit."""
    eligible = set(landmark_kinds(catalog))
    requested = eligible if kinds is None else set(kinds)
    if not requested.issubset(LANDMARKS):
        raise ValueError("地标筛选只接受已支持的官方类别。")
    report = {} if report is None else report
    report.update(requested=sorted(requested), visible=[], unverified=sorted(requested), restored=[])
    goals = dict.fromkeys(requested & eligible, True)
    if not goals:
        yield frame
        return
    changed = {}
    in_panel = False
    try:
        page = _open_panel(game, frame)
        in_panel = True
        page, missing = _apply(game, page, goals, changed=changed)
        report["visible"] = sorted(set(goals) - missing)
        report["unverified"] = sorted(requested - set(report["visible"]))
        frame = _close(game, page)
        in_panel = False
        yield frame
    finally:
        if changed:
            page = game.frame()
            if not in_panel:
                page = _open_panel(game, page)
                in_panel = True
            page, missing = _apply(game, page, changed)
            report["restored"] = sorted(set(changed) - missing)
            _close(game, page)
            if missing:
                raise RuntimeError(f"以下地标开关未能核实恢复结果：{', '.join(sorted(missing))}")
        elif in_panel:
            page = game.frame()
            read_filter_rows(page)
            _close(game, page)
