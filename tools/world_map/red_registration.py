"""Measure a cardinal map pan from a uniquely curved exterior red ridge."""

import cv2
import numpy as np

from .boundary import red_line_mask
from .stitch import RegistrationError, _terrain_pixels, _valid_pixels, _validate_tile


def _ridge(frame, mask):
    h, w = frame.shape[:2]
    valid = _valid_pixels(mask, (h, w))
    if valid is None:
        valid = np.ones((h, w), bool)
    land, has_sky = _terrain_pixels(frame, valid)
    if not has_sky:
        raise RegistrationError("视口没有可辨认的地图外星空及红线")
    red = red_line_mask(frame, valid)
    _, labels = cv2.connectedComponents(red.view(np.uint8))
    on_sky = labels[red & ~land]
    if len(on_sky) < 65:
        raise RegistrationError("星空上的原生红脊不足")
    counts = np.bincount(on_sky, minlength=int(labels.max()) + 1)
    selected = (counts >= 40)[labels] & red
    outline = selected & ~cv2.erode(selected.view(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    # The edge of a UI mask is not an edge of the red stroke.
    inside = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT)
    outline &= inside.astype(bool)
    yy, xx = np.nonzero(outline)
    if len(xx) < 90:
        raise RegistrationError("星空红线未给出足够轮廓像素")
    step = max(1, len(xx) // 1200)
    points = np.column_stack((xx[::step], yy[::step])).astype(np.int32)
    distance = cv2.distanceTransform((~outline).astype(np.uint8), cv2.DIST_L2, 3)
    return points, distance, valid


def _distances(source, target, dx, dy):
    points = source[0]
    _, distances, valid = target
    h, w = valid.shape
    x, y = points[:, 0] + dx, points[:, 1] + dy
    visible = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ix = np.flatnonzero(visible)
    ix = ix[valid[y[ix], x[ix]]]
    return ix, distances[y[ix], x[ix]]


def _costs(after, before, dx, dy):
    # Score each direction independently; large deviations may be a different
    # segment of the line or a new ridge entering from the other edge.
    scores = []
    for source, target, x, y in ((after, before, dx, dy), (before, after, -dx, -dy)):
        ix, d = _distances(source, target, x, y)
        if len(ix) < max(50, 0.14 * len(source[0])):
            return (30.,) * 4
        points = source[0][ix]
        # Two disjoint sets of 40px spatial blocks, each spanning the curve.
        groups = (points[:, 0] // 40 + points[:, 1] // 43) % 2
        for group in (0, 1):
            values = d[groups == group]
            if len(values) < 15:
                return (30.,) * 4
            scores.append(float(np.minimum(values, 10).mean()))
    return tuple(scores)


def _curved(source, target, dx, dy):
    ix, distances = _distances(source, target, dx, dy)
    points = source[0][ix[distances < 2.5]]
    if len(points) < 45 or max(np.ptp(points, axis=0)) < 85:
        return False
    # Overlapping local tangent estimates reject a single straight ridge even
    # if a one-axis mouse assumption alone would give it a plausible offset.
    _, vectors = np.linalg.eigh(np.cov(points.T))
    ordered = points[np.argsort(points @ vectors[:, -1])]
    directions = []
    for segment in np.array_split(ordered, 6):
        if len(segment) >= 6 and max(np.ptp(segment, axis=0)) >= 13:
            variance, axes = np.linalg.eigh(np.cov(segment.T))
            if variance[1] > 5 * max(variance[0], 0.01):
                directions.append((segment.mean(axis=0), axes[:, 1]))
    return any(abs(a @ b) < 0.972 and np.linalg.norm(p-q) >= 55 for i, (p, a) in enumerate(directions)
               for q, b in directions[i+1:])


def _long_bend(source, target, dx, dy):
    """Look for persistent deviations from a straight line over a long overlap."""
    ix, distances = _distances(source, target, dx, dy)
    points = source[0][ix[distances < 2.5]]
    if len(points) < 160:
        return False
    _, axes = np.linalg.eigh(np.cov(points.T))
    across, along = ((points - points.mean(axis=0)) @ axes).T
    if np.ptp(along) < 260:
        return False
    # Center the stroke in 12px bins so its own width, isolated bright pixels
    # and the staircase of a rasterized straight line cannot create a bend.
    bins = np.rint((along - along.min()) / 12).astype(int)
    profile = [(np.median(along[bins == i]), np.median(across[bins == i]))
               for i in np.unique(bins) if np.count_nonzero(bins == i) >= 6]
    if len(profile) < 23:
        return False
    x, y = np.asarray(profile).T
    residual = y - np.polyval(np.polyfit(x, y, 1), x)
    return np.ptp(np.percentile(residual, [10, 90])) > 2 and np.mean(residual**2) > 1


def _phase_confirms(source, target, dx, dy):
    # An independent whole-ridge Fourier peak must identify the same native
    # displacement without the pan direction or a search window around it.
    a, b = source[1], target[1]
    xx = np.flatnonzero((a == 0).any(axis=0) | (b == 0).any(axis=0))
    yy = np.flatnonzero((a == 0).any(axis=1) | (b == 0).any(axis=1))
    roi = np.s_[yy[0]:yy[-1]+1, xx[0]:xx[-1]+1]
    height, width = a[roi].shape
    pad_y = max(20, abs(dy) + 20 - height // 2)
    pad_x = max(20, abs(dx) + 20 - width // 2)
    padding = ((pad_y, pad_y), (pad_x, pad_x))
    first, second = (np.pad(ridge[roi] == 0, padding).astype(np.float32) for ridge in (a, b))
    (x, y), response = cv2.phaseCorrelate(first, second)
    return response >= 0.12 and max(abs(x - dx), abs(y - dy)) <= 1.25


def estimate_red_offset(before, after, expected, *, before_mask=None, after_mask=None):
    """Return native map displacement only when two independent ridge sets agree."""
    _validate_tile(before)
    _validate_tile(after)
    if before.shape != after.shape or (expected[0] and expected[1]):
        raise RegistrationError("外侧红线配准需要相同大小的视口和单轴手势")
    old, new = _ridge(before, before_mask), _ridge(after, after_mask)
    height, width = before.shape[:2]
    axis = 0 if expected[0] or not expected[1] else 1
    amount = expected[axis]
    reach = min(round((width, height)[axis] * 0.78), round(abs(amount) * 1.45) + 16)
    low, high = (-reach, 3) if amount < 0 else (-3, reach)
    across = 3
    if not amount:
        low, high, across = -11, 11, 11
    cache = {}

    def score(along, lateral):
        xy = (along, lateral) if axis == 0 else (lateral, along)
        if xy not in cache:
            cache[xy] = _costs(new, old, *xy)
        return np.mean(cache[xy])

    coarse = [(score(k, 0), k) for k in range(low, high + 1, 4)]
    # Keep separated competing minima, including remote, repeated curves.
    seeds = []
    for _, k in sorted(coarse):
        if all(abs(k - previous) > 7 for previous in seeds):
            seeds.append(k)
            if len(seeds) == 5:
                break
    for k in seeds:
        for j in range(max(low, k - 5), min(high, k + 5) + 1):
            for other in range(-across, across + 1):
                score(j, other)
    ranked = sorted(cache, key=lambda point: np.mean(cache[point]))
    best = ranked[0]
    cost = float(np.mean(cache[best]))
    max_group_cost = max(cache[best])
    if max_group_cost > 1.3:
        raise RegistrationError("红线重叠缺少可验证的弯曲特征，或双向残差过大")
    margin, group_drift = 0.28, 2
    if not _curved(new, old, *best):
        dx, dy = best
        # A long shallow bend may change direction by only five degrees. It
        # needs near-pixel-perfect agreement and a separate translation peak.
        if not (max_group_cost <= 0.10 and _long_bend(new, old, dx, dy)
                and _long_bend(old, new, -dx, -dy) and _phase_confirms(new, old, dx, dy)):
            raise RegistrationError("外侧红线的浅弯或直线无法独立确证位移")
        margin, group_drift = max(0.11, 3 * cost), 1
    distinct = [point for point in ranked if max(abs(point[0]-best[0]), abs(point[1]-best[1])) >= 6]
    if distinct and np.mean(cache[distinct[0]]) - cost < margin:
        raise RegistrationError("多个外侧红线位移同样合理")
    for group in range(4):
        local = min(ranked, key=lambda point: cache[point][group])
        if max(abs(local[0] - best[0]), abs(local[1] - best[1])) > group_drift:
            raise RegistrationError("红线不同区段或正反方向没有独立确认同一位移")
    return float(best[0]), float(best[1])
