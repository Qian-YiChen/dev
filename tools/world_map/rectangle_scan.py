"""Capture the camera's measured rectangular range, including all visible HUD-free pixels."""

import cv2
import numpy as np

from .mask import boundary_content_mask
from .scan import MapScan, ScanError


def _footprint_bands(mask, limits):
    """Disjoint world rectangles covering all reachable translations of the static HUD mask."""
    left, top, right, bottom = limits
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    x0, y0, x1, y1 = int(xs[0]), int(ys[0]), int(xs[-1])+1, int(ys[-1])+1
    mask = mask[y0:y1, x0:x1]
    rectangles = []
    cuts = [0, *(np.flatnonzero(np.any(mask[1:] != mask[:-1], axis=1)) + 1), len(mask)]
    for start, end in zip(cuts, cuts[1:]):
        edges = np.flatnonzero(np.diff(np.pad(mask[start].astype(np.int8), (1, 1))))
        for first, stop in zip(edges[::2], edges[1::2]):
            rectangles.append((left+x0+int(first), top+y0+int(start),
                               right+x0+int(stop), bottom+y0+int(end)))
    # Overlapping translated runs must only count once when auditing cropped or damaged PNGs.
    heights = sorted({y for _, y0r, _, y1r in rectangles for y in (y0r, y1r)})
    bands = []
    for y0r, y1r in zip(heights, heights[1:]):
        spans = sorted((a, c) for a, b, c, d in rectangles if b <= y0r < d)
        merged = []
        for a, c in spans:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], c)
            else:
                merged.append([a, c])
        bands.extend((a, y0r, c, y1r) for a, c in merged)
    return bands, (left+x0, top+y0, right+x1, bottom+y1)


def reachable_footprint(mask, limits):
    """Union of a static viewport mask translated to every reachable integer camera origin."""
    bands, bounds = _footprint_bands(mask, limits)
    left, top, right, bottom = bounds
    target = np.zeros((bottom-top, right-left), dtype=bool)
    for x0, y0, x1, y1 in bands:
        target[y0-top:y1-top, x0-left:x1-left] = True
    return target, bounds


def _overlap(bounds, origin, shape):
    left, top, right, bottom = bounds
    x, y = origin
    height, width = shape
    x0, y0, x1, y1 = max(left, x), max(top, y), min(right, x+width), min(bottom, y+height)
    if x0 < x1 and y0 < y1:
        return np.s_[y0-top:y1-top, x0-left:x1-left], np.s_[y0-y:y1-y, x0-x:x1-x]
    return None


def audit_rectangle_coverage(report, coverage, origin, mask):
    """Independently recount missing native pixels from the recorded limits and the PNG alpha."""
    sides = ("top", "right", "bottom", "left")
    limits = report.get("limits")
    if (report.get("closure_verified") is not True or not isinstance(limits, (list, tuple))
            or len(limits) != 4 or not all(type(v) is int for v in limits)):
        return None, "尚未完成实测矩形四边、双轴平移和闭环复核。"
    left, top, right, bottom = limits
    corners = ((left, top), (right, top), (right, bottom), (left, bottom))
    if right-left <= 2 or bottom-top <= 2:
        return None, "矩形双轴平移范围不足。"

    def near(point, reference):
        return (isinstance(point, (list, tuple)) and len(point) == 2
                and all(type(v) is int for v in point)
                and max(abs(a-b) for a, b in zip(point, reference)) <= 2)

    perimeter = report.get("perimeter")
    corners_recorded = report.get("corners")
    if not isinstance(perimeter, dict) or not isinstance(corners_recorded, dict):
        return None, "矩形报告缺少四边或四角的记录。"
    for i, side in enumerate(sides):
        edge = perimeter.get(side)
        name = ("top_left", "top_right", "bottom_right", "bottom_left")[i]
        if not (isinstance(edge, dict) and near(corners_recorded.get(name), corners[i])
                and near(edge.get("start"), corners[i]) and near(edge.get("end"), corners[(i+1) % 4])
                and type(edge.get("steps")) is int and edge["steps"] > 0 and edge.get("outward_stop") is True):
            return None, f"矩形 {side} 边缺少有效的实测证据。"
    bands, bounds = _footprint_bands(mask, limits)
    if tuple(report.get("target_bounds") or ()) != bounds:
        return None, "报告中的矩形像素范围与视口蒙版不符。"
    target_pixels = observed = 0
    for band in bands:
        x0, y0, x1, y1 = band
        target_pixels += (x1-x0) * (y1-y0)
        overlap = _overlap(band, origin, coverage.shape)
        if overlap:
            observed += int(np.count_nonzero(coverage[overlap[1]]))
    if report.get("target_pixels") != target_pixels:
        return None, "报告中的可拍像素数与实测范围、视口蒙版不符。"
    missing = target_pixels - observed
    outside = int(np.count_nonzero(coverage)) - observed
    if outside:
        return missing, f"实测矩形可拍范围之外有 {outside} 个不透明像素，请核对画布坐标及透明通道。"
    return missing, (f"矩形可拍范围内仍有 {missing} 个未采像素。" if missing else None)


class _UnreachedCamera(ScanError):
    """The camera remains registered, so other targets can be tried."""


class RectangleScan(MapScan):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("mask_factory", boundary_content_mask)
        super().__init__(*args, **kwargs)
        self._fixed_mask = self.mask.copy()
        self._seen = set()
        self._row_positions = set()
        self._remaining = None
        self._missing = 0
        self.rectangle_report = {
            "phase": "seek_corner", "corners": {}, "perimeter": {}, "limits": None,
            "target_bounds": None, "target_pixels": None, "uncovered_pixels": None,
        }
        self._directions = {"left": (-self.step_x, 0), "right": (self.step_x, 0),
                            "top": (0, -self.step_y), "bottom": (0, self.step_y)}

    @property
    def _position(self):
        return round(self.x), round(self.y)

    def _record(self):
        if not np.array_equal(self.mask, self._fixed_mask):
            raise ScanError("视口有效蒙版发生变化，无法核验矩形范围。")
        self.x, self.y = self.mosaic.align(self.tile, self.x, self.y, self.mask)
        pos = self._position
        self.mosaic.add(self.tile, *pos, self.mask)
        if pos not in self._seen:
            self._seen.add(pos)
            self.positions.append(pos)
            self.grid_ids.append(pos)
            self.grid_cell = pos
            self._index_current()
            self._row_positions.add(pos[1])
            self.rows = len(self._row_positions)
        if self._remaining is not None:
            self._mark_covered(pos)

    def _mark_covered(self, pos):
        overlap = _overlap(self.rectangle_report["target_bounds"], pos, self._fixed_mask.shape)
        if overlap:
            out, src = overlap
            remaining = self._remaining[out]
            valid = self._fixed_mask[src]
            self._missing -= int(np.count_nonzero(remaining & valid))
            remaining[valid] = False
            self.rectangle_report["uncovered_pixels"] = self._missing

    def _verify_view(self, reference, mask):
        delta = self._measure(reference, self.tile, (0, 0), before_mask=mask, after_mask=self.mask)
        if max(abs(d) for d in delta) > 2:
            raise ScanError(f"复拍地形与矩形参考画面偏移 {delta}，无法确认边界。")

    def _advance(self, dx, dy):
        before = self._position
        moved = self._move(dx, dy)
        if not moved:
            h, w = self.tile.shape[:2]
            x, y = before
            reference, mask = self.mosaic._read_region(x, y, x+w, y+h)
            self._verify_view(reference, mask)
        self._record()
        return moved

    def _limit(self, direction, parallel_axis=None, outward=None):
        start = self._position
        steps = 0
        while self._advance(*self._directions[direction]):
            steps += 1
            if parallel_axis is not None and abs(self._position[parallel_axis]-start[parallel_axis]) > 2:
                raise ScanError("沿矩形边缘平移时偏离了该边，无法确认矩形范围。")
            if outward and steps == 1:
                self._probe(outward)
        return steps

    def _probe(self, direction):
        if self._advance(*self._directions[direction]):
            raise ScanError(f"向 {direction} 复测时相机仍能移动，此边并非矩形平移极限。")

    def _perimeter(self):
        self._limit("left")
        self._limit("top")
        self._probe("left")
        report = self.rectangle_report
        report["phase"] = "perimeter"
        first = self._position
        corner_image, corner_mask = self.tile.copy(), self.mask.copy()
        corners = report["corners"]
        corners["top_left"] = first
        for side, direction, axis, corner in (
            ("top", "right", 1, "top_right"), ("right", "bottom", 0, "bottom_right"),
            ("bottom", "left", 1, "bottom_left"), ("left", "top", 0, "top_left"),
        ):
            start = self._position
            steps = self._limit(direction, parallel_axis=axis, outward=side)
            end = self._position
            if steps == 0 or abs(end[1-axis] - start[1-axis]) <= 2:
                raise ScanError(f"矩形 {side} 边没有可核实的移动距离，请检查地图是否可以拖动。")
            self._probe(side)
            if corner in corners and max(abs(a-b) for a, b in zip(end, corners[corner])) > 2:
                raise ScanError("绕行四边后未回到同一左上角。")
            corners.setdefault(corner, end)
            report["perimeter"][side] = {"start": start, "end": end, "steps": steps,
                                         "outward_stop": True}
            self.log(f"矩形 {side} 边已实测 {start} → {end}。")
        self._verify_view(corner_image, corner_mask)
        left, top = first
        right, bottom = corners["bottom_right"]
        for key, expected in (("top_right", (right, top)), ("bottom_left", (left, bottom))):
            if max(abs(a-b) for a, b in zip(corners[key], expected)) > 2:
                raise ScanError("四角复测坐标不符合矩形平移范围。")
        if right <= left or bottom <= top:
            raise ScanError("无法确认横向和纵向相机平移范围。")
        report["limits"] = (left, top, right, bottom)
        report["closure_verified"] = True
        report["perimeter_views"] = len(self.positions)

    def _goto(self, target):
        # Correct against the measured result of every stroke, including partially clamped strokes.
        for axis, step in enumerate((self.step_x, self.step_y)):
            while abs(delta := target[axis]-self._position[axis]) > 1:
                command = max(-step, min(delta, step))
                stroke = (0, command) if axis else (command, 0)
                if not self._advance(*stroke):
                    raise _UnreachedCamera(f"补拍时无法抵达已测矩形内的机位 {target}。")
                if abs(target[axis]-self._position[axis]) >= abs(delta):
                    raise _UnreachedCamera(f"补拍机位 {target} 的定位误差未收敛。")

    def _next_hole(self, deferred):
        rows = np.flatnonzero(self._remaining.any(axis=1))
        picks = []
        for row in rows[np.unique(np.linspace(0, len(rows)-1, min(5, len(rows)), dtype=int))]:
            columns = np.flatnonzero(self._remaining[row])
            for i in (0, -1, len(columns)//2):
                col = int(columns[i])
                point = (int(row), col)
                tries = deferred.get(point, 0)
                if tries < 2:
                    picks.append((tries, int(row), abs(self.x+self.mask.shape[1]/2
                                  -self.rectangle_report["target_bounds"][0]-col), col))
        if not picks:
            raise ScanError("其余矩形缺口多次补拍仍不可达，已保留真实像素。")
        tries, row, _, column = min(picks)
        return row, column, tries

    def _fill(self):
        report = self.rectangle_report
        left, top, right, bottom = report["limits"]
        self._remaining, report["target_bounds"] = reachable_footprint(self._fixed_mask, report["limits"])
        self._missing = report["target_pixels"] = int(self._remaining.sum())
        report["phase"] = "fill"
        for pos in self.positions:
            self._mark_covered(pos)
        # Favor clear interior pixels when multiple camera positions can expose a hole.
        clearance = cv2.distanceTransform(np.pad(self._fixed_mask.astype(np.uint8), 1),
                                          cv2.DIST_L2, 3)[1:-1, 1:-1]
        h, w = clearance.shape
        origin_x, origin_y = report["target_bounds"][:2]
        deferred = {}
        while self._missing:
            row, column, tries = self._next_hole(deferred)
            x, y = origin_x+column, origin_y+row
            x0, x1 = max(0, x-right), min(w, x-left+1)
            y0, y1 = max(0, y-bottom), min(h, y-top+1)
            scores = clearance[y0:y1, x0:x1]
            # A deferred target may also be visible from the opposite side of the best-clearance plateau.
            if tries:
                iy, ix = np.unravel_index(np.argmax(scores[::-1, ::-1]), scores.shape)
                py, px = scores.shape[0]-1-iy, scores.shape[1]-1-ix
            else:
                py, px = np.unravel_index(np.argmax(scores), scores.shape)
            camera = (int(x-x0-px), int(y-y0-py))
            try:
                self._goto(camera)
            except _UnreachedCamera as exc:
                self.log(f"矩形补拍暂缓：{exc}")
            if self._remaining[row, column]:
                deferred[row, column] = tries+1

    def validate_coverage(self, coverage, origin):
        report = self.rectangle_report
        missing, error = audit_rectangle_coverage(report, coverage, origin, self._fixed_mask)
        report["uncovered_pixels"] = missing
        return missing, error

    def save_last_confirmed(self):
        # A failed registration may already have changed the live camera; only recorded poses are safe.
        if not self.positions and self.moves == 0:
            self._record()

    def run(self):
        self._record()
        self._perimeter()
        self._fill()
        self.finished = True
        self.rectangle_report["phase"] = "complete"
