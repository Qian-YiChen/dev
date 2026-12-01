"""Rephotograph selected map pixels using measured positions on a trusted map."""

import cv2
import numpy as np

from .__main__ import verify_clean_frame
from .mask import boundary_content_mask
from .resume import _global_pose
from .scan import MapScan, ScanError
from .stitch import RegistrationError


def _locate(tile, valid, image, trusted, previous):
    # Try the recent neighbourhood first. A drag is a search hint only:
    # _global_pose requires independent unique patches and native-pixel verification.
    if previous is not None:
        x, y = previous
        h, w = valid.shape
        left, top = max(0, x-w), max(0, y-h)
        right, bottom = min(image.shape[1], x+2*w), min(image.shape[0], y+2*h)
        region = np.s_[top:bottom, left:right]
        try:
            (px, py), _ = _global_pose(tile, valid, image[region], trusted[region])
            return round(left+px), round(top+py)
        except (RegistrationError, ScanError):
            pass
    (px, py), _ = _global_pose(tile, valid, image, trusted)
    return round(px), round(py)


def _copy_observed(image, trusted, remaining, tile, valid, pose):
    x, y = pose
    h, w = valid.shape
    left, top = max(0, x), max(0, y)
    right, bottom = min(image.shape[1], x+w), min(image.shape[0], y+h)
    if right <= left or bottom <= top:
        raise ScanError("补拍视口落在地图画布以外。")
    dest = np.s_[top:bottom, left:right]
    source = np.s_[top-y:bottom-y, left-x:right-x]
    write = remaining[dest] & valid[source]
    added = int(np.count_nonzero(write))
    if added:
        image[dest][write, :3] = tile[source][write]
        if image.shape[2] == 4:
            image[dest][write, 3] = 255
        trusted[dest] |= write
        remaining[dest] &= ~write
    return added


def _nearest_missing(remaining, bounds, center):
    # Search rows nearest the camera first; keep memory bounded even for a
    # large irregular erasure. A covered target can be a single native pixel.
    x, y, w, h = bounds
    area = remaining[y:y+h, x:x+w]
    cx, cy = center[0]-x, center[1]-y
    rows = np.flatnonzero(area.any(axis=1))
    best = np.inf
    for i in np.argsort(abs(rows-cy)):
        row = int(rows[i])
        vertical = (row-cy)**2
        if vertical >= best:
            break
        cols = np.flatnonzero(area[row])
        col = int(cols[np.abs(cols-cx).argmin()])
        distance = vertical + (col-cx)**2
        if distance < best:
            best, point = distance, (x+col, y+row)
    return point


def _next_drag(delta, steps, pose, canvas_shape, blocked):
    x, y = delta
    sx, sy = steps
    horizontal = (int(np.clip(x, -sx, sx)), 0)
    vertical = (0, int(np.clip(y, -sy, sy)))
    choices = [horizontal, vertical] if abs(x)/sx >= abs(y)/sy else [vertical, horizontal]
    # If a direction is immobile from all three press points, approach the
    # same area from another camera position. Bound this detour and favour
    # the side toward the centre of the reference canvas.
    h, w = canvas_shape
    if choices[0][0]:
        side = max(4, sy//2) * (1 if pose[1] < h//2 else -1)
        choices.extend(((0, side), (0, -side)))
    else:
        side = max(4, sx//2) * (1 if pose[0] < w//2 else -1)
        choices.extend(((side, 0), (-side, 0)))
    for dx, dy in choices:
        if dx or dy:
            direction = (int(np.sign(dx)), int(np.sign(dy)))
            if direction not in blocked:
                return dx, dy
    raise ScanError("从当前机位和备用落点都无法接近选区，已停止补拍。")


def repair_pixels(game, first_frame, viewport, pan, reference, known, target, *,
                  max_moves=500, verify_frame=verify_clean_frame, log=print):
    """Return a complete native image and the independently located camera observations."""
    if (reference.dtype != np.uint8 or reference.ndim != 3 or reference.shape[2] not in (3, 4)
            or known.shape != reference.shape[:2] or target.shape != known.shape
            or known.dtype != np.bool_ or target.dtype != np.bool_):
        raise ValueError("局部补拍需要原生大小的地图和对应的布尔覆盖蒙版。")
    remaining = target.copy()
    total = int(np.count_nonzero(remaining))
    if not total or max_moves < 0:
        raise ValueError("补拍选区不能为空，拖动上限必须为非负。")
    image = reference.copy()
    trusted = known & ~remaining
    if reference.shape[2] == 4:
        trusted &= reference[:, :, 3] == 255
    # Discard old target RGB before registration: it can itself be the bad seam.
    image[remaining] = 0
    scan = MapScan(game, first_frame, viewport, verify_frame=verify_frame, mask_factory=boundary_content_mask)
    tile, valid = scan.tile, scan.mask
    vx, vy, vw, vh = cv2.boundingRect(valid.view(np.uint8))
    center = vx + vw//2, vy + vh//2
    bounds = cv2.boundingRect(remaining.view(np.uint8))
    steps = scan.step_x, scan.step_y
    origins = []
    previous = command = None
    blocked = {}
    attempts = visits = 0
    missing, moves = total, 0
    while True:
        for attempt in range(2):
            try:
                pose = _locate(tile, valid, image, trusted, previous)
                break
            except (RegistrationError, ScanError) as exc:
                if attempt:
                    raise ScanError("补拍画面无法在可信地形上定位，请将地图移到选区旁仍能看清原地形的位置。") from exc
                tile, valid = scan._view(game.frame())
        gained = _copy_observed(image, trusted, remaining, tile, valid, pose)
        missing -= gained
        origins.append(list(pose))
        if gained:
            log(f"局部补拍：已更新 {total-missing:,}/{total:,} 像素。")
            blocked.clear()
            visits = 0
        if not missing:
            return image, {"selected_pixels": total, "replaced_pixels": total, "remaining_pixels": 0,
                           "moves": moves, "frames": len(origins), "camera_origins": origins}
        if moves >= max_moves:
            raise ScanError(f"达到 {max_moves} 次拖动上限，仍有 {missing:,} 个选区像素待拍。")
        if previous is None:
            log(f"局部补拍已定位，选区有 {total:,} 个像素。")
        stationary = previous is not None and max(abs(a-b) for a, b in zip(pose, previous, strict=True)) <= 2
        location = (round(pose[0]/4), round(pose[1]/4))
        stopped = blocked.setdefault(location, set())
        if stationary:
            attempts += 1
            if attempts == 3:
                stopped.add(tuple(int(np.sign(v)) for v in command))
                attempts = 0
                log("局部补拍：同向三个落点均未移动，改从另一机位接近。")
        else:
            attempts = 0
        if not attempts:
            camera_center = pose[0]+center[0], pose[1]+center[1]
            px, py = _nearest_missing(remaining, bounds, camera_center)
            command = _next_drag((px-camera_center[0], py-camera_center[1]), steps, pose, known.shape, stopped)
        # Count revisits without new pixels separately from travel towards a
        # distant target. Do not keep changing press points indefinitely.
        if stationary:
            visits += 1
            if visits >= 18:
                raise ScanError(f"连续更换补拍落点仍无法前进，剩余 {missing:,} 个像素。")
        else:
            visits = 0
        dx, dy = command
        offset_x, offset_y = viewport.drag_offsets(dx, dy)[attempts]
        if pan is None:
            game.drag(*viewport.drag_points(dx, dy, offset_x=offset_x, offset_y=offset_y))
        else:
            pan.drag(game, viewport, dx, dy, offset_x=offset_x, offset_y=offset_y)
        previous = pose
        moves += 1
        tile, valid = scan._view(game.frame())
