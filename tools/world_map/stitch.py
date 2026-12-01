"""Register overlapping map viewports and assemble their original BGR pixels."""

from itertools import pairwise

import cv2
import numpy as np


class RegistrationError(ValueError):
    """Two viewports could not be placed with a unique, supported translation."""


class NoTerrainError(RegistrationError):
    """The map exterior leaves insufficient terrain to establish a displacement."""


def _validate_tile(tile):
    if tile.dtype != np.uint8 or tile.ndim != 3 or tile.shape[2] != 3:
        raise ValueError("地图截图必须是三通道 uint8 BGR 图像")
    if min(tile.shape[:2]) == 0:
        raise ValueError("地图截图为空")


def _valid_pixels(mask, shape):
    if mask is None:
        return None
    if mask.shape != shape or mask.dtype not in (np.bool_, np.uint8):
        raise ValueError("地图有效区域蒙版必须是与截图同宽高的布尔或 uint8 单通道图像")
    return mask.astype(bool, copy=False)


def _terrain_pixels(image, valid):
    """Exclude the edge-connected warm brown star field from pose measurement."""
    height, width = image.shape[:2]
    stride = max(1, min(8, min(height, width) // 90))
    size = (max(1, width // stride), max(1, height // stride))
    sample = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.int16)
    blue, green, red = cv2.split(sample)
    # Samples of the exterior in the game have BGR values around (18, 21, 24).
    # Keep black masks, dark green land, and blue or grey water distinct.
    brown = ((blue >= 10) & (blue <= 40) & (green <= 45) & (red <= 54)
             & (green >= blue - 1) & (green <= blue + 13)
             & (red >= green - 1) & (red <= green + 14) & (red >= blue + 2))
    allowed = (np.ones(brown.shape, dtype=np.uint8) if valid is None else
               cv2.resize(valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST))
    brown &= allowed.astype(bool)
    minimum = max(12, int(0.06 * np.count_nonzero(allowed)))
    if np.count_nonzero(brown) < minimum:
        return valid, False
    # Thin orbit lines and star points can cross the background. Only large
    # components attached to the exterior of the usable viewport are removed.
    closed = cv2.morphologyEx(brown.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    closed &= allowed
    _, labels, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    interior = cv2.erode(allowed, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    touching = np.unique(labels[allowed != interior])
    large = touching[(touching != 0) & (stats[touching, cv2.CC_STAT_AREA] >= minimum)]
    if not len(large):
        return valid, False
    exterior = np.isin(labels, large).astype(np.uint8)
    terrain = cv2.resize(exterior, (width, height), interpolation=cv2.INTER_NEAREST) == 0
    if valid is not None:
        terrain &= valid
    return terrain, True


def _patch_positions(mask, patch):
    if mask is None:
        return None
    kernel = np.ones((patch, patch), dtype=np.uint8)
    valid = cv2.erode(mask.astype(np.uint8), kernel, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return valid[:mask.shape[0] - patch + 1, :mask.shape[1] - patch + 1]


def _axis_search(size, expected, patch, *, edge, expanded):
    # When a drag reaches an edge its displacement can be anywhere from zero
    # to the requested distance. Allow some inertial overshoot and lateral drift.
    reach = min(round(size * 0.78), abs(expected) + max(8, round(abs(expected) * 0.35)))
    drift = max(3, round(size * 0.015))
    low = -reach if expected < 0 else -drift
    high = reach if expected > 0 else drift
    nominal = max(-reach, min(reach, expected))
    first, last = 0, size - patch
    if not expanded:
        first = max(first, -nominal)
        last = min(last, last - nominal)
    if last < first:
        raise RegistrationError("拖动距离过大，相邻截图需要保留重叠区域")
    if edge and expected and not expanded:
        span = max(patch, round((last - first) * 0.48))
        if expected > 0:
            last = min(last, first + span)
        else:
            first = max(first, last - span)
    # In the whole-frame fallback the true overlap can occupy only a few
    # cells. Sample it more densely than the directional edge strip.
    cell_edges = np.unique(np.linspace(first, last + 1, 7 if expanded else 5).round().astype(int))
    if expanded:
        low, high = -size, size
    return low, high, cell_edges


def _anchors(image, patch, xs, ys, valid=None):
    # Country and ocean viewports may have just a few small islands or icons.
    # Select real structure within each cell instead of sampling a fixed grid.
    corners = cv2.cornerMinEigenVal(image, blockSize=3)
    strength = cv2.boxFilter(corners, -1, (patch, patch), anchor=(0, 0))
    selected = []
    for y0, y1 in pairwise(ys):
        for x0, x1 in pairwise(xs):
            mask = None if valid is None else valid[y0:y1, x0:x1]
            if mask is not None and not np.any(mask):
                continue
            _, _, _, (x, y) = cv2.minMaxLoc(strength[y0:y1, x0:x1], mask=mask)
            x, y = x0 + x, y0 + y
            if all(max(abs(x - px), abs(y - py)) >= patch // 2 for px, py in selected):
                selected.append((x, y))
    return selected


def _peak_offset(line, i):
    if i == 0 or i == len(line) - 1:
        return 0.0
    left, center, right = (float(v) for v in line[i - 1:i + 2])
    curvature = 2 * (2 * center - left - right)
    if curvature <= 0:
        return 0.0
    return float(np.clip((right - left) / curvature, -0.5, 0.5))


def _match(region, template, valid=None):
    if template.std() < 3:
        return None
    scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    if valid is not None:
        scores[valid == 0] = -2
    _, best, _, (mx, my) = cv2.minMaxLoc(scores)
    if best < 0.80:
        return None
    fx = fy = 0.0
    if best < 0.9999:  # Identical source pixels are already exactly aligned.
        if valid is None or np.all(valid[my, max(0, mx - 1):mx + 2]):
            fx = _peak_offset(scores[my], mx)
        if valid is None or np.all(valid[max(0, my - 1):my + 2, mx]):
            fy = _peak_offset(scores[:, mx], my)
    # Similar peaks at distant positions are common on repeating ocean textures.
    scores[max(0, my - 3):my + 4, max(0, mx - 3):mx + 4] = -1
    if best - scores.max() < 0.05:
        return None
    return mx + fx, my + fy


def _consensus(votes):
    if len(votes) < 3:
        return None
    votes = np.array(votes)
    near = np.abs(votes[:, None] - votes[None, :]).max(axis=2) <= 1
    inliers = votes[near[near.sum(axis=1).argmax()]]
    if len(inliers) < max(3, len(votes) * 0.65):
        return None
    return tuple(float(v) for v in np.median(inliers, axis=0))


def _overlap_matches(before, after, dx, dy, before_mask, after_mask):
    height, width = before.shape
    old_slice = np.s_[max(0, dy):min(height, height + dy), max(0, dx):min(width, width + dx)]
    new_slice = np.s_[max(0, -dy):min(height, height - dy), max(0, -dx):min(width, width - dx)]
    old, new = before[old_slice], after[new_slice]
    valid = np.ones(old.shape, dtype=bool)
    if before_mask is not None:
        valid &= before_mask[old_slice]
    if after_mask is not None:
        valid &= after_mask[new_slice]
    if np.count_nonzero(valid) < max(144, old.size * 0.04):
        return False
    # Check the wider overlap as well: a few fixed HUD elements can agree on
    # zero even though the map underneath has moved or the map has closed.
    agreeing = 0
    informative = 0
    for y0, y1 in pairwise(np.linspace(0, old.shape[0], 5, dtype=int)):
        for x0, x1 in pairwise(np.linspace(0, old.shape[1], 5, dtype=int)):
            mask = valid[y0:y1, x0:x1]
            if np.count_nonzero(mask) < max(25, mask.size * 0.04):
                continue
            old_block = old[y0:y1, x0:x1][mask]
            new_block = new[y0:y1, x0:x1][mask]
            contrast = max(float(old_block.std()), float(new_block.std()))
            if contrast >= 3:
                error = float(cv2.absdiff(old_block, new_block).mean())
                informative += 1
                agreeing += error <= max(5, 0.45 * contrast)
    return informative >= 2 and agreeing >= 0.65 * informative


def estimate_offset(before, after, expected, *, before_mask=None, after_mask=None):
    """Report the measured translation to the nearest original pixel."""
    measured = estimate_offset_precise(before, after, expected, before_mask=before_mask, after_mask=after_mask)
    return tuple(round(v) for v in measured)


def _edge_votes(source, target, source_positions, target_positions, expected, patch, expanded, *, edge_only=False):
    height, width = source.shape
    dx, dy = expected
    horizontal = abs(dx) / width >= abs(dy) / height
    left, right, xs = _axis_search(width, dx, patch, edge=horizontal, expanded=expanded)
    top, bottom, ys = _axis_search(height, dy, patch, edge=not horizontal, expanded=expanded)
    if edge_only and expanded and (dx or dy):
        # A larger target search must not move the source templates out of
        # the incoming overlap edge. It is the screenshot edge that locates
        # the next tile, even when a drag has an unexpected gain.
        _, _, xs = _axis_search(width, dx, patch, edge=horizontal, expanded=False)
        _, _, ys = _axis_search(height, dy, patch, edge=not horizontal, expanded=False)
    votes = []
    for x, y in _anchors(source, patch, xs, ys, source_positions):
        template = source[y:y + patch, x:x + patch]
        x0, x1 = max(0, x + left), min(width - patch, x + right)
        y0, y1 = max(0, y + top), min(height - patch, y + bottom)
        candidates = None if target_positions is None else target_positions[y0:y1 + 1, x0:x1 + 1]
        match = _match(target[y0:y1 + patch, x0:x1 + patch], template, candidates)
        if match is not None:
            votes.append((x0 + match[0] - x, y0 + match[1] - y))
    return votes


def _plausible(measured, expected, width, height):
    for value, command, size in zip(measured, expected, (width, height), strict=True):
        if abs(value) > 0.82 * size:
            return False
        if command == 0 and abs(value) > max(5, 0.06 * size):
            return False
        if command * value < 0 and abs(value) > 3:
            return False
    return True


def estimate_offset_precise(before, after, expected, *, before_mask=None, after_mask=None, edge_only=False):
    """Return the second viewport's top-left (x, y) relative to the first.

    expected describes the commanded map displacement in pixels (opposite the
    mouse drag). It limits the search direction, never supplies the answer.
    """
    _validate_tile(before)
    _validate_tile(after)
    if before.shape != after.shape:
        raise RegistrationError("相邻截图尺寸不同，请保持窗口大小和地图缩放不变")
    height, width = before.shape[:2]
    if min(height, width) < 48:
        raise RegistrationError("地图视窗太小，无法验证相邻截图的重叠")
    old = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    new = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    # Exclude the one-pixel Gaussian footprint beside every decoration as well.
    masks = []
    least_terrain = 1.0
    for tile, raw in ((before, before_mask), (after, after_mask)):
        mask = _valid_pixels(raw, (height, width))
        mask, star_field = _terrain_pixels(tile, mask)
        if star_field:
            valid_area = height * width if raw is None else np.count_nonzero(raw)
            terrain_area = np.count_nonzero(mask)
            least_terrain = min(least_terrain, terrain_area / max(1, valid_area))
            if terrain_area < 144 or least_terrain < 0.002:
                raise NoTerrainError("拖动后的有效区域只剩地图外星空，无法凭地形确认位移或平移边界")
        if mask is not None:
            mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        masks.append(mask)
    old_mask, new_mask = masks
    patch = max(12, min(56, min(height, width) // 7))
    old_positions, new_positions = (_patch_positions(mask, patch) for mask in masks)
    reverse = -expected[0], -expected[1]
    for expanded in (False, True):
        # Search the incoming edge of the new viewport in the old one, then
        # independently search the opposite edge of the old viewport in the new.
        forward = _edge_votes(new, old, new_positions, old_positions, expected, patch, expanded, edge_only=edge_only)
        backward = _edge_votes(old, new, old_positions, new_positions, reverse, patch, expanded, edge_only=edge_only)
        backward = [(-x, -y) for x, y in backward]
        a, b = _consensus(forward), _consensus(backward)
        if edge_only and any(expected) and (a is None or b is None):
            continue
        if a is None and b is None:
            continue
        if a is not None and b is not None and max(abs(a[0] - b[0]), abs(a[1] - b[1])) > 1:
            continue
        measured = _consensus(forward + backward)
        if measured is None or not _plausible(measured, expected, width, height):
            continue
        if _overlap_matches(old, new, round(measured[0]), round(measured[1]), old_mask, new_mask):
            return measured
    if least_terrain < 0.15:
        raise NoTerrainError("星空之外的重叠地形不足以确认位移或平移边界")
    raise RegistrationError("相邻截图的有效边缘与重叠区无法唯一匹配，可能是空白、重复纹理、遮挡或图层变化")


class Mosaic:
    """Store each covered pixel once, including viewports at negative positions."""

    _block_size = 512

    def __init__(self, max_pixels=120_000_000):
        self._blocks = {}
        self._bounds = None
        self._last_rect = None
        self._max_pixels = max_pixels

    def add(self, tile, x, y, mask=None, *, clip=None):
        _validate_tile(tile)
        height, width = tile.shape[:2]
        mask = _valid_pixels(mask, (height, width))
        if clip is not None:
            left, top = max(x, clip[0]), max(y, clip[1])
            right, bottom = min(x + width, clip[2]), min(y + height, clip[3])
            if left >= right or top >= bottom:
                return
            roi = np.s_[top-y:bottom-y, left-x:right-x]
            tile = tile[roi]
            mask = None if mask is None else mask[roi]
            x, y, width, height = left, top, right - left, bottom - top
        bounds = (x, y, x + width, y + height)
        if self._bounds is not None:
            left, top, right, bottom = self._bounds
            bounds = (min(left, x), min(top, y), max(right, x + width), max(bottom, y + height))
        if (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]) > self._max_pixels:
            raise ValueError("地图尺寸超过像素上限，请确认可用内存后调整 --max-megapixels。")
        self._bounds = bounds
        self._last_rect = (x, y, x + width, y + height)
        side = self._block_size
        for by in range(y // side, (y + height - 1) // side + 1):
            for bx in range(x // side, (x + width - 1) // side + 1):
                if (bx, by) not in self._blocks:
                    self._blocks[bx, by] = (np.zeros((side, side, 3), dtype=np.uint8),
                                            np.zeros((side, side), dtype=bool))
                image, coverage = self._blocks[bx, by]
                x0, y0 = max(x, bx * side), max(y, by * side)
                x1, y1 = min(x + width, (bx + 1) * side), min(y + height, (by + 1) * side)
                target = np.s_[y0 - by * side:y1 - by * side, x0 - bx * side:x1 - bx * side]
                source = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
                write = ~coverage[target]
                if mask is not None:
                    write &= mask[source]
                np.copyto(image[target], tile[source], where=write[:, :, None])
                coverage[target] |= write

    def _read_region(self, left, top, right, bottom):
        image = np.zeros((bottom - top, right - left, 3), dtype=np.uint8)
        coverage = np.zeros(image.shape[:2], dtype=bool)
        side = self._block_size
        for by in range(top // side, (bottom - 1) // side + 1):
            for bx in range(left // side, (right - 1) // side + 1):
                if (bx, by) not in self._blocks:
                    continue
                block, mask = self._blocks[bx, by]
                x0, y0 = max(left, bx * side), max(top, by * side)
                x1, y1 = min(right, (bx + 1) * side), min(bottom, (by + 1) * side)
                target = np.s_[y0 - top:y1 - top, x0 - left:x1 - left]
                source = np.s_[y0 - by * side:y1 - by * side, x0 - bx * side:x1 - bx * side]
                image[target] = block[source]
                coverage[target] = mask[source]
        return image, coverage

    def align(self, tile, x, y, mask=None, *, neighbor_bounds=None):
        """Verify a floating position against already captured non-adjacent views."""
        _validate_tile(tile)
        mask = _valid_pixels(mask, tile.shape[:2])
        if self._last_rect is None:
            return x, y
        radius = 12
        height, width = tile.shape[:2]
        if min(height, width) < 48:
            return x, y
        mask, _ = _terrain_pixels(tile, mask)
        x_base, y_base = round(x), round(y)
        left, top = x_base - radius, y_base - radius
        reference, covered = self._read_region(left, top, x_base + width + radius, y_base + height + radius)
        covered, _ = _terrain_pixels(reference, covered)
        if neighbor_bounds is not None:
            neighbors = np.zeros_like(covered)
            for x0, y0, x1, y1 in neighbor_bounds:
                neighbors[max(0, y0 - top):max(0, y1 - top), max(0, x0 - left):max(0, x1 - left)] = True
            covered &= neighbors
        # Never use the immediate predecessor to "confirm" its own measurement.
        # Exclude even pixels in it that an older tile also happened to cover.
        x0, y0, x1, y1 = self._last_rect
        covered[max(0, y0 - top):max(0, y1 - top), max(0, x0 - left):max(0, x1 - left)] = False
        patch = min(48, min(height, width) // 6)
        area = patch + 2 * radius
        if np.count_nonzero(covered) < 3 * area * area:
            return x, y
        valid = _patch_positions(covered, area)
        if mask is not None:
            interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
            valid &= _patch_positions(interior, patch)
        if not np.any(valid):
            return x, y
        old = cv2.GaussianBlur(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        new = cv2.GaussianBlur(cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        xs = np.unique(np.linspace(0, valid.shape[1], 7).round().astype(int))
        ys = np.unique(np.linspace(0, valid.shape[0], 7).round().astype(int))
        votes = []
        discrepancies = []
        for px, py in _anchors(new, patch, xs, ys, valid=valid):
            template = new[py:py + patch, px:px + patch]
            region = old[py:py + area, px:px + area]
            contrast = template.std()
            if contrast >= 4:
                center = region[radius:radius + patch, radius:radius + patch]
                discrepancies.append(cv2.absdiff(center, template).mean() > max(7, 0.65 * contrast))
            match = _match(region, template)
            if match is not None:
                votes.append((x_base + match[0] - radius, y_base + match[1] - radius))
        measured = _consensus(votes)
        if measured is None:
            if len(discrepancies) >= 3 and np.mean(discrepancies) > 0.7:
                raise RegistrationError("跨行重叠与已拼接地图明显不符，无法可靠校正位置")
            return x, y
        error = max(abs(measured[0] - x), abs(measured[1] - y))
        if error > 4:
            raise RegistrationError(f"跨行重叠相对于预计位置错开 {error:.1f} 像素，已停止拼接")
        # The mosaic stores original pixels on an integer grid. Small residuals
        # reflect normal sampling of different fractional camera positions.
        return measured if error > 0.6 else (x, y)

    def render(self):
        """Return BGR image, boolean coverage mask and original top-left (x, y)."""
        if self._bounds is None:
            raise ValueError("没有可拼接的地图截图")
        image, coverage = self._read_region(*self._bounds)
        return image, coverage, self._bounds[:2]
