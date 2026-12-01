"""Navigate among registered native-resolution viewports on the red-boundary map."""

from collections import deque

import numpy as np

from .scan import MapScan, ScanError
from .stitch import NoTerrainError, RegistrationError, _terrain_pixels


class TerrainScan(MapScan):
    """Record and revisit adjacent camera positions using verified terrain or red strokes."""

    directions = ((1, 0), (0, 1), (-1, 0), (0, -1))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.skipped_edges = []
        self.links = {}
        self._red_certified_frame = None

    def _measure(self, before, after, expected, *, before_mask, after_mask):
        measure = super()._measure
        if self.pan is None:
            return measure(before, after, expected, before_mask=before_mask, after_mask=after_mask)
        from .red_registration import estimate_red_offset

        try:
            result = measure(before, after, expected, before_mask=before_mask, after_mask=after_mask)
            if max(map(abs, result)) > 1 or not any(expected):
                return result
            land, sky = _terrain_pixels(after, after_mask)
            if not sky or np.count_nonzero(land) > 0.15 * np.count_nonzero(after_mask):
                return result
            raise NoTerrainError("星空里的静止纹理不能确认地图碰边")
        except RegistrationError as terrain_error:
            try:
                offset = estimate_red_offset(before, after, expected, before_mask=before_mask, after_mask=after_mask)
            except RegistrationError as red_error:
                raise type(terrain_error)(f"{terrain_error}；{red_error}") from red_error
            self._red_certified_frame = after
            return offset

    @property
    def terrain_report(self):
        return {"start_cell": [0, 0], "visited_cells": list(self.grid_bounds),
                "skipped_edges": self.skipped_edges, "exploration_finished": self.finished}

    def _observation_masks(self):
        return _terrain_pixels(self.tile, self.mask)

    def registration_mask(self):
        return self.mask

    def _record(self, cell):
        land, _ = self._observation_masks()
        if self._red_certified_frame is self.tile:
            land = self.mask
        if np.count_nonzero(land) < 144:
            raise NoTerrainError("所选位置只有地图外星空，请将起点放在可见地形上")
        x, y = round(self.x), round(self.y)
        # A verified geographical pose supports every unobstructed pixel,
        # including a continuation of the red stroke over the map's exterior.
        self.mosaic.add(self.tile, x, y, mask=self.mask)
        self.grid_cell = cell
        self.positions.append((x, y))
        self.grid_ids.append(cell)
        self._index_current()
        self.rows = len({row for _, row in self.grid_bounds})

    def _back_to(self, cell):
        # Revisit by the measured canvas coordinates. A clamped or inertial
        # gesture need not have moved the same distance as its inverse.
        target_x, target_y = self.grid_bounds[cell][:2]
        for _ in range(4):
            dx, dy = round(target_x - self.x), round(target_y - self.y)
            if max(abs(dx), abs(dy)) <= 2:
                break
            sx, sy = (dx, 0) if abs(dx) >= abs(dy) else (0, dy)
            moved = self._move(sx, sy)
            if not moved:
                break
        if max(abs(target_x - self.x), abs(target_y - self.y)) > 3:
            raise ScanError("无法返回已确认的相邻格，已保存可信范围")
        h, w = self.tile.shape[:2]
        original, covered = self.mosaic._read_region(target_x, target_y, target_x + w, target_y + h)
        ox, oy = self._measure(original, self.tile, (0, 0), before_mask=covered, after_mask=self.mask)
        if max(abs(ox), abs(oy)) > 3:
            raise ScanError("返回后的地形与已有邻格位置不一致")
        self.x, self.y = target_x + ox, target_y + oy
        self.grid_cell = cell

    def _try_edge(self, cell, direction):
        a, b = direction
        dx, dy = a * self.step_x, b * self.step_y
        if not self._move(dx, dy):
            return "stationary_after_offset_retries"
        adjacent = [(cell[0] + x, cell[1] + y) for x, y in self.directions]
        bounds = [self.grid_bounds[pos] for pos in adjacent if pos in self.grid_bounds]
        self.x, self.y = self.mosaic.align(self.tile, self.x, self.y, mask=self.registration_mask(),
                                           neighbor_bounds=bounds)
        # Distinct grid indices can meet at the same clamped camera position.
        if any(max(abs(left - self.x), abs(top - self.y)) <= 3 for left, top, _, _ in self.grid_bounds.values()):
            self._back_to(self.grid_cell)
            return "already_observed_position"
        self._record(cell)
        self.failed_pair = None
        return None

    def begin(self):
        """Index the current viewport as the origin without changing the zoom."""
        if not self.grid_bounds:
            self._record((0, 0))
            self.links[(0, 0)] = set()

    def save_last_confirmed(self):
        if not self.positions:
            land, _ = self._observation_masks()
            if np.count_nonzero(land) >= 144:
                self._record((0, 0))

    def move_neighbor(self, direction):
        """Reach a four-neighbor cell, or report why this edge could not be used."""
        if self.grid_cell is None or direction not in self.directions:
            raise ValueError("先调用 begin()，再传入四向单位步长")
        source = self.grid_cell
        target = source[0] + direction[0], source[1] + direction[1]
        if target in self.grid_bounds:
            self.go_to(target)
            return None
        reason = self._try_edge(target, direction)
        if reason:
            self.skipped_edges.append({"from": source, "direction": direction, "reason": reason})
        else:
            self.links[source].add(target)
            self.links[target] = {source}
        return reason

    def go_to(self, target):
        """Return to a visited cell along known four-neighbor viewports."""
        if target not in self.grid_bounds:
            raise ValueError("目标地形格尚未确认")
        parents = {self.grid_cell: None}
        pending = deque(parents)
        while pending and target not in parents:
            cell = pending.popleft()
            for other in self.links[cell]:
                if other not in parents:
                    parents[other] = cell
                    pending.append(other)
        if target not in parents:
            raise ScanError("没有通往目标格的已知地形路径")
        route = []
        while parents[target] is not None:
            route.append(target)
            target = parents[target]
        for cell in reversed(route):
            self._back_to(cell)
