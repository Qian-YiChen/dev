"""Rejoin a previous maximum-zoom boundary survey after matching its actual pixels."""

import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .boundary_scan import BoundaryScan
from .scan import ScanError
from .stitch import Mosaic, RegistrationError, _anchors, _patch_positions, _terrain_pixels, estimate_offset_precise


def _pair(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(type(n) is int for n in value):
        raise ScanError("旧地图缺少有效的二维整数坐标")
    return tuple(value)


def _saved_trace_direction(boundary, origin, coverage):
    direction = boundary.get("trace_direction")
    if direction is None:
        return None
    if not isinstance(direction, dict) or boundary.get("seed") is None:
        raise ScanError("旧图的单向追踪记录缺少红线种子或方向锚点")
    anchors = {}
    for key in ("cut", "start", "return_end"):
        point = _pair(direction.get(key))
        x, y = point[0] - origin[0], point[1] - origin[1]
        if not (0 <= y < coverage.shape[0] and 0 <= x < coverage.shape[1] and coverage[y, x]):
            raise ScanError("旧图的单向追踪锚点不在已拍覆盖区域")
        anchors[key] = point
    if len(set(anchors.values())) != len(anchors):
        raise ScanError("旧图的单向追踪切口和两端坐标重复")
    return anchors


def _window(image, valid, x, y, w, h):
    ih, iw = valid.shape
    left, top, right, bottom = max(0, x), max(0, y), min(iw, x + w), min(ih, y + h)
    if right <= left or bottom <= top:
        raise ScanError("当前视口在旧地图的已知范围之外")
    if left == x and top == y and right == x + w and bottom == y + h:
        return image[y:bottom, x:right, :3], valid[y:bottom, x:right]
    pixels = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), bool)
    dest = np.s_[top-y:bottom-y, left-x:right-x]
    pixels[dest] = image[top:bottom, left:right, :3]
    mask[dest] = valid[top:bottom, left:right]
    return pixels, mask


def _global_pose(tile, mask, image, coverage):
    # Sample an integer lattice, so a global thumbnail coordinate maps back by
    # exactly scale. INTER_AREA on arbitrary output dimensions would distort it.
    h, w = tile.shape[:2]
    scale = min(6, max(1, min(h, w) // 120))

    def thumbnail(frame):
        rh, rw = frame.shape[:2]
        return cv2.resize(frame[:rh // scale * scale, :rw // scale * scale],
                          (rw // scale, rh // scale), interpolation=cv2.INTER_AREA)

    old = cv2.cvtColor(thumbnail(image), cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    new = cv2.cvtColor(thumbnail(tile), cv2.COLOR_BGR2GRAY)
    terrain, _ = _terrain_pixels(tile, mask)
    # 255 keeps a partly uncovered thumbnail block distinguishable from full.
    known = thumbnail(coverage.astype(np.uint8) * 255) == 255
    ground = thumbnail(terrain.astype(np.uint8) * 255) == 255
    patch = max(12, min(30, min(new.shape) // 5))
    old_ok, new_ok = _patch_positions(known, patch), _patch_positions(ground, patch)
    xs = np.linspace(0, new.shape[1] - patch + 1, 6, dtype=int)
    ys = np.linspace(0, new.shape[0] - patch + 1, 6, dtype=int)
    votes = []
    for x, y in _anchors(new, patch, xs, ys, new_ok):
        sample = new[y:y+patch, x:x+patch]
        if sample.std() < 3:
            continue
        scores = cv2.matchTemplate(old, sample, cv2.TM_CCOEFF_NORMED)
        scores[old_ok == 0] = -2
        _, peak, _, (px, py) = cv2.minMaxLoc(scores)
        if peak < 0.73:
            continue
        scores[max(0, py-3):py+4, max(0, px-3):px+4] = -2
        if peak - scores.max() >= 0.04:
            votes.append((px-x, py-y))
    if len(votes) < 3:
        raise ScanError("当前地形在旧地图中没有足够的独立唯一匹配")
    votes = np.asarray(votes)
    near = np.abs(votes[:, None] - votes[None, :]).max(axis=2) <= 1
    consensus = votes[near[near.sum(axis=1).argmax()]]
    if len(consensus) < max(3, 0.72 * len(votes)):
        raise ScanError("当前地形对应多个旧图位置，无法安全恢复坐标")
    x, y = (int(v) for v in np.rint(np.median(consensus, axis=0) * scale))
    ref, available = _window(image, coverage, x, y, w, h)
    dx, dy = estimate_offset_precise(ref, tile, (0, 0), before_mask=available, after_mask=mask)
    if max(abs(dx), abs(dy)) > scale * 2 + 2:
        raise ScanError("原生像素配准与全图定位不一致，已取消续扫")
    return (x + dx, y + dy), len(consensus)


def _indexed_poses(scan, report, coverage):
    ids, origins = report.get("tile_grid_col_row"), report.get("tile_origins")
    if (not isinstance(ids, list) or not isinstance(origins, list) or not ids or
            len(ids) != len(origins) or report.get("tiles") != len(ids)):
        raise ScanError("旧图格号与视口坐标数量不符")
    h, w = scan.tile.shape[:2]
    ih, iw = coverage.shape
    union = np.zeros_like(coverage)
    poses = {}
    for raw_cell, raw_pos in zip(ids, origins, strict=True):
        cell, (x, y) = _pair(raw_cell), _pair(raw_pos)
        if cell in poses or min(x, y) < 0 or x + w > iw or y + h > ih:
            raise ScanError("旧图存在重复格号或视口越界")
        poses[cell] = (x, y)
        union[y:y+h, x:x+w] |= scan.mask
    # This check also supports the older manifest without a mask signature.
    # Only the same content mask at every documented position recreates its alpha.
    if (0, 0) not in poses or not np.array_equal(union, coverage):
        raise ScanError("按照当前视口及蒙版无法复原旧图覆盖，已取消续扫")
    return poses


def _links(poses, mask):
    links = {cell: set() for cell in poses}
    h, w = mask.shape
    for cell, (x, y) in poses.items():
        for a, b in ((1, 0), (0, 1)):
            other = cell[0] + a, cell[1] + b
            if other not in poses:
                continue
            dx, dy = poses[other][0] - x, poses[other][1] - y
            if abs(dx) >= w or abs(dy) >= h or (a and (dx <= 0 or abs(dy) > 5)) or (b and (dy <= 0 or abs(dx) > 5)):
                continue
            own = mask[max(0, dy):h+min(0, dy), max(0, dx):w+min(0, dx)]
            adjacent = mask[max(0, -dy):h+min(0, -dy), max(0, -dx):w+min(0, -dx)]
            if np.count_nonzero(own & adjacent) >= mask.sum() * 0.12:
                links[cell].add(other)
                links[other].add(cell)
    seen = {(0, 0)}
    todo = deque(seen)
    while todo:
        for cell in links[todo.popleft()] - seen:
            seen.add(cell)
            todo.append(cell)
    if len(seen) != len(poses):
        raise ScanError("旧图中有已采格不能通过相邻且重叠的地形视口连接")
    return links


def resume_boundary(scan, source_directory):
    """Restore a fresh BoundaryScan from a read-only partial survey and rejoin it."""
    if not isinstance(scan, BoundaryScan) or scan.positions or scan.verify_frame is None:
        raise ScanError("续扫需要新的最大倍率已验证红线采集会话")
    source = Path(source_directory).resolve()
    report = json.loads((source / "capture.json").read_text(encoding="utf-8"))
    if (report.get("status") != "incomplete" or report.get("scope") != "red_boundary" or
            report.get("zoom_verified_each_frame") is not True or report.get("viewport") != vars(scan.viewport) or
            _pair(report.get("client_size")) != scan.shape[::-1]):
        raise ScanError("旧图任务、逐帧最大倍率证据、游戏分辨率或视口与当前会话不符")
    width, height = _pair(report.get("size"))
    if min(width, height) <= 0 or width * height > scan.mosaic._max_pixels:
        raise ScanError("旧图尺寸超出本次像素上限")
    world_origin = _pair(report.get("origin"))
    image = cv2.imdecode(np.fromfile(source / "partial.png", np.uint8), cv2.IMREAD_UNCHANGED)
    if (image is None or image.dtype != np.uint8 or image.ndim != 3 or
            image.shape[:2] != (height, width) or image.shape[2] not in (3, 4)):
        raise ScanError("旧图的 partial.png 尺寸或格式与报告不符")
    if image.shape[2] == 4:
        alpha = image[:, :, 3]
        if np.any((alpha != 0) & (alpha != 255)):
            raise ScanError("旧图覆盖透明度不符合原生导出格式")
        coverage = alpha != 0
    else:
        coverage = np.ones((height, width), bool)
    poses = _indexed_poses(scan, report, coverage)
    if poses[(0, 0)] != (-world_origin[0], -world_origin[1]):
        raise ScanError("旧图初始格与世界坐标原点不符")
    boundary = report.get("boundary") or {}
    previous_mask = boundary.get("viewport_mask_sha256")
    if previous_mask is not None and previous_mask != scan.boundary_report["viewport_mask_sha256"]:
        raise ScanError("当前固定视口蒙版与旧图的原始蒙版签名不符")
    direction = _saved_trace_direction(boundary, world_origin, coverage)
    links = _links(poses, scan.mask)
    (mx, my), matched = _global_pose(scan.tile, scan.mask, image, coverage)
    h, w = scan.tile.shape[:2]
    # Re-read only actual covered pixels from the old PNG. Original raw frames
    # are not required and the input directory is never used for output.
    seed = boundary.get("seed")
    if seed is not None:
        seed = _pair(seed)
    seed_cells = []
    mosaic = Mosaic(max_pixels=scan.mosaic._max_pixels)
    bounds, views = {}, {}
    for cell, (x, y) in poses.items():
        left, top = x + world_origin[0], y + world_origin[1]
        tile = image[y:y+h, x:x+w, :3]
        mosaic.add(tile, left, top, mask=scan.mask)
        bounds[cell] = left, top, left+w, top+h
        view = views[cell] = scan._make_view(tile, scan.mask, (left, top))
        if seed is not None and view.seed is not None:
            sx, sy = seed[0] - view.x, seed[1] - view.y
            if 0 <= sx < view.w and 0 <= sy < view.h:
                row = np.unpackbits(view.red[max(0, sy-3):sy+4], axis=1, count=view.w)
                if row[:, max(0, sx-3):sx+4].any():
                    seed_cells.append(cell)
    if seed is not None and not seed_cells:
        raise ScanError("旧图的目标红线种子在保存像素上未能复核")

    # Importing a large mosaic can take long enough for the camera to move.
    # Recheck after its expensive reconstruction, before choosing where to drag.
    fresh_tile, fresh_mask = scan._view(scan.game.frame())
    if not np.array_equal(scan.mask, fresh_mask):
        raise ScanError("导入旧图期间视口蒙版发生变化，已取消续扫")
    try:
        dx, dy = estimate_offset_precise(scan.tile, fresh_tile, (0, 0), before_mask=scan.mask, after_mask=fresh_mask)
        same_pose = max(abs(dx), abs(dy)) <= 1
    except RegistrationError:
        same_pose = False
    if same_pose:
        mx, my = mx + dx, my + dy
    else:
        (mx, my), matched = _global_pose(fresh_tile, fresh_mask, image, coverage)
    nearest = min(poses, key=lambda p: np.hypot(poses[p][0]-mx, poses[p][1]-my))
    if abs(poses[nearest][0]-mx) > 0.68*w or abs(poses[nearest][1]-my) > 0.68*h:
        raise ScanError("已定位当前画面，但附近没有能直接校验返回的旧地形格")

    scan.tile, scan.mask = fresh_tile, fresh_mask
    scan.mosaic, scan.grid_bounds, scan.views = mosaic, bounds, views
    scan.grid_ids = list(poses)
    scan.positions = [position[:2] for position in bounds.values()]
    scan.links = links
    scan.rows = len({row for _, row in poses})
    scan.x, scan.y = mx + world_origin[0], my + world_origin[1]
    scan.grid_cell = nearest
    scan.boundary_report["resume"] = {"source": str(source), "reused_cells": len(poses),
                                      "native_origin_in_old_png": [mx, my], "independent_matches": matched,
                                      "fresh_pose_check": "stationary" if same_pose else "global_relocalization",
                                      "rejoined_cell": nearest, "previous_moves": report.get("moves")}
    if seed_cells:
        scan.resume_seed_cell = min(seed_cells, key=lambda p: abs(p[0]-nearest[0])+abs(p[1]-nearest[1]))
        scan.boundary_report["seed"] = seed
        if direction is not None:
            scan.boundary_report["trace_direction"] = direction
    del image, coverage
    scan._back_to(nearest)
    scan.log(f"当前帧已通过全图及原生像素配准，恢复 {len(poses)} 个旧格，当前已复核格 {nearest}。")
    return scan
