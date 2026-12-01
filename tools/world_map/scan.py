"""Walk a single map layer without changing its zoom. Coordinates are client pixels."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .mask import map_content_mask
from .stitch import Mosaic, estimate_offset_precise


class ScanError(RuntimeError):
    pass


@dataclass(frozen=True)
class Viewport:
    left: int
    top: int
    right: int
    bottom: int

    @classmethod
    def from_fractions(cls, shape, fractions):
        left, top, right, bottom = fractions
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("视口需满足 0 ≤ 左 < 右 ≤ 1 且 0 ≤ 上 < 下 ≤ 1。")
        height, width = shape[:2]
        view = cls(round(left * width), round(top * height), round(right * width), round(bottom * height))
        if min(view.right - view.left, view.bottom - view.top) < 96:
            raise ValueError("视口太小，请至少保留 96×96 像素。")
        return view

    def crop(self, frame):
        return np.ascontiguousarray(frame[self.top:self.bottom, self.left:self.right])

    def drag_offsets(self, dx, dy):
        # Moving perpendicular to the gesture keeps both ends well inside the map.
        if abs(dy) >= abs(dx):
            shift = max(1, round((self.right - self.left) / 10))
            return ((0, 0), (shift, 0), (-shift, 0))
        shift = max(1, round((self.bottom - self.top) / 10))
        return ((0, 0), (0, -shift), (0, shift))

    def drag_points(self, dx, dy, *, offset_x=0, offset_y=0):
        # Drag the artwork opposite to the desired camera movement.
        cx, cy = (self.left + self.right) // 2, (self.top + self.bottom) // 2
        start = (cx + dx // 2, cy + dy // 2)
        end = start[0] - dx, start[1] - dy
        shift_x = max(self.left-min(start[0], end[0]), min(offset_x, self.right-1-max(start[0], end[0])))
        shift_y = max(self.top-min(start[1], end[1]), min(offset_y, self.bottom-1-max(start[1], end[1])))
        return (start[0]+shift_x, start[1]+shift_y), (end[0]+shift_x, end[1]+shift_y)


class MapScan:
    """Measure camera motion on verified frames for tracing and local repairs."""

    def __init__(self, game, first_frame, viewport, *, max_moves=500, max_pixels=100_000_000,
                 log: Callable[[str], None] = print, mask_factory=map_content_mask, pan=None, verify_frame=None):
        self.game = game
        self.pan = pan
        self.verify_frame = verify_frame
        self.shape = first_frame.shape[:2]
        self.viewport = viewport
        self.mask_factory = mask_factory
        self.rejected_frame = None
        self.tile, self.mask = self._view(first_frame)
        self.x = self.y = self.moves = 0
        self.max_moves = max_moves
        self.log = log
        self.mosaic = Mosaic(max_pixels=max_pixels)
        self.positions = []
        self.grid_ids = []
        self.grid_cell = None
        self.grid_bounds = {}
        self.rows = 0
        self.finished = False
        self.failed_pair = None
        ys = np.flatnonzero(self.mask.any(axis=1))
        xs = np.flatnonzero(self.mask.any(axis=0))
        if not len(xs) or not len(ys):
            raise ScanError("所选视口已被四周蒙版完全遮住。")
        self.step_x = max(1, round((int(xs[-1] - xs[0]) + 1) * 0.42))
        self.step_y = max(1, round((int(ys[-1] - ys[0]) + 1) * 0.42))

    def _view(self, frame):
        if self.verify_frame is not None:
            # A transient overlay may obscure the zoom indicator. Keep the
            # camera stationary and only accept a freshly verified frame.
            for attempt in range(3):
                if frame.shape[:2] != self.shape:
                    self.rejected_frame = frame.copy()
                    raise ScanError("采集时客户区分辨率发生变化。")
                try:
                    self.verify_frame(frame)
                    break
                except RuntimeError:
                    if attempt == 2:
                        self.rejected_frame = frame.copy()
                        raise
                    frame = self.game.frame()
        mask = self.mask_factory(frame.shape, frame=frame)
        return self.viewport.crop(frame[:, :, :3]), self.viewport.crop(mask)

    def _measure(self, before, after, expected, *, before_mask, after_mask):
        return estimate_offset_precise(before, after, expected, before_mask=before_mask, after_mask=after_mask)

    def _move(self, dx, dy):
        # Retry only after the actual overlap has verified a stationary map.
        for offset_x, offset_y in self.viewport.drag_offsets(dx, dy):
            if self._move_once(dx, dy, offset_x, offset_y):
                return True
        return False

    def _move_once(self, dx, dy, offset_x, offset_y):
        if self.moves >= self.max_moves:
            raise ScanError(f"已达到 {self.max_moves} 次拖动上限，尚未确认边界。")
        self.moves += 1
        if self.pan is None:
            self.game.drag(*self.viewport.drag_points(dx, dy, offset_x=offset_x, offset_y=offset_y))
        else:
            self.pan.drag(self.game, self.viewport, dx, dy, offset_x=offset_x, offset_y=offset_y)
        frame = self.game.frame()
        if frame.shape[:2] != self.shape:
            raise ScanError("采集时客户区分辨率发生变化。")
        tile, mask = self._view(frame)
        try:
            ox, oy = self._measure(self.tile, tile, (dx, dy), before_mask=self.mask, after_mask=mask)
        except ValueError:
            self.failed_pair = ((self.tile, self.mask), (tile, mask))
            raise
        along, across = (ox, oy) if dx else (oy, ox)
        command = dx or dy
        if abs(across) > 3 or (along * command < 0 and abs(along) > 2):
            raise ScanError(f"实际位移 {(ox, oy)} 与拖动方向 {(dx, dy)} 不符。")
        self.tile, self.mask = tile, mask
        self.x += ox
        self.y += oy
        if self.moves % 25 == 0:
            self.log(f"已完成 {self.moves} 次拖动，已记录 {len(self.grid_bounds)} 格。")
        return abs(along) > 1

    def _index_current(self):
        x, y = self.positions[-1]
        h, w = self.tile.shape[:2]
        self.grid_bounds[self.grid_cell] = (x, y, x + w, y + h)
