"""Relocate a boundary scan against its existing registered photographs."""

import numpy as np

from .resume import _global_pose
from .scan import ScanError
from .stitch import RegistrationError


def _registration_error(exc):
    # Only registration or an indeterminate return position is recoverable.
    # A rejected UI, lost device, user stop or budget limit must propagate.
    if isinstance(exc, RegistrationError):
        return True
    return isinstance(exc, ScanError) and (
        isinstance(exc.__cause__, RegistrationError) or str(exc).startswith((
            "无法返回已确认的相邻格", "返回后的地形与已有邻格位置不一致",
            "离开可定位地形后无法重认最近邻格", "实际位移 "
        ))
    )


def relocalize(scan):
    """Locate a verified fresh frame without input, then return to a measured graph vertex."""
    cell = scan.grid_cell
    if cell not in scan.grid_bounds or scan.verify_frame is None:
        raise ScanError("尚无可用于重定位的已确认地图格或逐帧校验。")
    candidates = {cell, *scan.links.get(cell, ())}
    for dx, dy in scan.directions:
        neighbor = cell[0]+dx, cell[1]+dy
        if neighbor in scan.grid_bounds:
            candidates.add(neighbor)
    bounds = [scan.grid_bounds[p] for p in candidates]
    left, top = min(b[0] for b in bounds), min(b[1] for b in bounds)
    right, bottom = max(b[2] for b in bounds), max(b[3] for b in bounds)
    reference, coverage = scan.mosaic._read_region(left, top, right, bottom)
    # A transient effect can still cover the first valid map frame after an
    # error. Repeat passive matching once before asking the camera to move.
    for attempt in range(2):
        tile, valid = scan._view(scan.game.frame())
        try:
            (rx, ry), votes = _global_pose(tile, valid, reference, coverage)
            break
        except (RegistrationError, ScanError):
            if attempt:
                raise
    x, y = left+rx, top+ry
    ix, iy = round(x), round(y)
    h, w = valid.shape
    choices = []
    for vertex in candidates:
        vx, vy, vr, vb = scan.grid_bounds[vertex]
        # A direct measured return must retain substantial stable overlap.
        if abs(vx-x) > 0.65*w or abs(vy-y) > 0.65*h:
            continue
        x0, y0, x1, y1 = max(vx, ix), max(vy, iy), min(vr, ix+w), min(vb, iy+h)
        if x1 <= x0 or y1 <= y0:
            continue
        shared = valid[y0-iy:y1-iy, x0-ix:x1-ix] & coverage[y0-top:y1-top, x0-left:x1-left]
        evidence = int(np.count_nonzero(shared))
        if evidence >= max(144, int(0.15*np.count_nonzero(valid))):
            choices.append((abs(vx-x)/w + abs(vy-y)/h, -evidence, vertex))
    if not choices:
        raise ScanError("新帧虽然已匹配，但与任何可直接返回的邻格均缺少稳定地形重叠。")
    _, negative_evidence, target = min(choices)
    # The registered pose is real even in the event that a following return
    # gesture fails. Do not substitute the requested drag distance for a pose.
    scan.x, scan.y = x, y
    scan.tile, scan.mask = tile, valid
    scan._back_to(target)
    return {"measured_origin": [float(x), float(y)], "rejoined_cell": list(target), "fresh_frames": attempt+1,
            "independent_matching_patches": int(votes), "shared_pixels": -negative_evidence}
