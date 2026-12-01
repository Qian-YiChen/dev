"""Trace a photographed red boundary before collecting its polygon interior."""

from collections import deque
from dataclasses import dataclass
from hashlib import sha256

import cv2
import numpy as np

from .boundary import _centers, _large_holes, _neighbors, _short_spur_root, _skeleton, analyze_boundary, red_line_mask
from .mask import boundary_content_mask
from .scan import ScanError
from .stitch import RegistrationError
from .terrain_scan import TerrainScan


@dataclass
class _View:
    x: int
    y: int
    w: int
    h: int
    valid: np.ndarray
    red: np.ndarray
    seed: tuple | None


class _ViewAttempts:
    """Try fresh cells first, then another approach, then a previously blocked gesture."""

    def __init__(self, phase, report, directions):
        self.tried = set()
        self.blocked = {}
        self.counts = {}
        self.directions = directions
        self.report = {"retry_budget": {"trace": 8, "fill": 16}[phase],
                       "max_retries_per_cell": 2, "retries_used": 0, "events": []}
        report.setdefault("view_retries", {})[phase] = self.report

    def exclusions(self):
        blocked_approaches = set()
        exhausted = set()
        for (x, y) in self.blocked:
            approaches = {((x-dx, y-dy), (dx, dy)) for dx, dy in self.directions}
            blocked_approaches.update(approaches)
            if self.counts.get((x, y), 0) >= self.report["max_retries_per_cell"]:
                exhausted.update(approaches)
        yield self.tried | blocked_approaches
        if not self.blocked or self.report["retries_used"] >= self.report["retry_budget"]:
            return
        # A newly reached neighbor can see the old target from a different angle.
        yield self.tried | exhausted
        retryable = set().union(*self.blocked.values())
        yield (self.tried - retryable) | exhausted

    def record(self, cell, direction, reason, views):
        edge = (cell, direction)
        target = cell[0]+direction[0], cell[1]+direction[1]
        self.tried.add(edge)
        retry = target in self.blocked
        if retry:
            self.counts[target] = self.counts.get(target, 0) + 1
            self.report["retries_used"] += 1
        if reason in ("stationary_after_two_drags", "stationary_after_offset_retries", "return_blocked_at_known_cell"):
            self.blocked.setdefault(target, set()).add(edge)
        elif not retry:
            return
        elif not reason:
            del self.blocked[target]
        else:
            self.blocked[target].discard(edge)
        self.report["events"].append({"source": cell, "direction": direction, "target": target,
                                      "reason": reason or "reached", "retry": self.counts.get(target, 0),
                                      "confirmed_views": views})


class BoundaryScan(TerrainScan):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("mask_factory", boundary_content_mask)
        super().__init__(*args, **kwargs)
        self.views = {}
        self._painted = set()
        self._raster_origin = None
        self._covered = self._red = None
        self._tip_blocks = {}
        self._relocalizing = False
        self._view_bounds = cv2.boundingRect(self.mask.astype(np.uint8))
        x, y, w, h = self._view_bounds
        self._view_mask = self.mask[y:y+h, x:x+w]
        self._hud_distance = cv2.distanceTransform(self._view_mask.astype(np.uint8), cv2.DIST_C, 3)
        self.boundary_report = {"phase": "seed", "seed": None, "seed_search_radius": 2,
                                "coordinates": "pixels_relative_to_initial_viewport", "gap_visits": [],
                                "viewport_mask_sha256": sha256(np.packbits(self.mask).tobytes()).hexdigest(),
                                "boundary_cells": [], "fill_cells": [], "status": "unverified"}

    def _move(self, dx, dy):
        try:
            return super()._move(dx, dy)
        except RegistrationError as exc:
            # The measured pose must be recovered before issuing another drag.
            raise ScanError(f"红线拖动后的位置未经确认：{exc}") from exc

    def _recover_to(self, cell, error):
        from .recovery import _registration_error, relocalize

        if (self._relocalizing or not _registration_error(error) or self.verify_frame is None
                or self.moves >= self.max_moves or self.rejected_frame is not None):
            raise error
        history = self.boundary_report.setdefault("registration_recoveries", [])
        if len(history) >= 3:
            raise ScanError("本轮红线采集已用完三次地形重定位，已保留可信范围") from error
        entry = {"source_cell": self.grid_cell, "return_cell": cell, "moves": self.moves, "error": str(error)}
        history.append(entry)
        self.log(f"正在用新帧核对已拍地形，重新定位后返回格 {cell}。")
        self._relocalizing = True
        try:
            # Only after independent patches and native-pixel verification may
            # relocalize send a correction based on the measured displacement.
            entry.update(relocalize(self))
            self.go_to(cell)
        except (RuntimeError, ValueError, OSError) as exc:
            entry.update(result="not_recovered", detail=str(exc))
            raise ScanError(f"红线采集未能安全返回已知格 {cell}：{exc}") from exc
        finally:
            self._relocalizing = False
        entry["result"] = "rejoined"

    def _back_to(self, cell):
        try:
            super()._back_to(cell)
        except (RegistrationError, ScanError) as exc:
            self._recover_to(cell, exc)

    def _try_edge(self, cell, direction):
        source = self.grid_cell
        try:
            return super()._try_edge(cell, direction)
        except (RegistrationError, ScanError) as exc:
            self._recover_to(source, exc)
        # A verified return does not certify the attempted neighbor. Visit it
        # through the ordinary registration and recording path, at most once more.
        return super()._try_edge(cell, direction)

    def _record(self, cell):
        super()._record(cell)
        if len(self.grid_bounds) % 10 == 0:
            phase = {"seed": "寻找红线", "trace": "追踪红线", "fill": "补拍内部"}[self.boundary_report["phase"]]
            self.log(f"{phase}，已确认 {len(self.grid_bounds)} 格，当前格 {cell}，累计拖动 {self.moves} 次。")

    def _observe(self):
        return self._index_view(self.grid_cell, self.tile, self.mask)

    def _index_view(self, cell, tile, mask):
        if cell not in self.views:
            self.views[cell] = self._make_view(tile, mask, self.grid_bounds[cell][:2])
        return self.views[cell]

    def _make_view(self, tile, mask, position):
        ix, iy, w, h = self._view_bounds
        valid = mask[iy:iy+h, ix:ix+w]
        red = red_line_mask(tile[iy:iy+h, ix:ix+w], valid)
        x, y = position
        x, y = x + ix, y + iy
        _, labels, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8))
        # Short isolated marks can still contribute to native global analysis,
        # but only a sustained stroke may direct the camera into a new cell.
        big = np.flatnonzero((stats[:, cv2.CC_STAT_AREA] >= 64)
                             & (np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= 68))
        big = big[big != 0]
        seed = None
        if len(big):
            component = big[np.argmax(stats[big, cv2.CC_STAT_AREA])]
            yy, xx = np.nonzero(labels == component)
            nearest = np.argmin((xx - w / 2)**2 + (yy - h / 2)**2)
            seed = (int(x + xx[nearest]), int(y + yy[nearest]))
        return _View(x, y, w, h, np.packbits(valid, axis=1), np.packbits(red, axis=1), seed)

    def _seek_seed(self):
        if getattr(self, "resume_seed_cell", None) is not None:
            return self.resume_seed_cell
        pending = deque([(0, 0)])
        discovered = {(0, 0)}
        while pending:
            cell = pending.popleft()
            self.go_to(cell)
            view = self._observe()
            if view.seed is not None:
                self.boundary_report["seed"] = view.seed
                return cell
            for direction in self.directions:
                neighbor = cell[0] + direction[0], cell[1] + direction[1]
                if neighbor in discovered or abs(neighbor[0]) + abs(neighbor[1]) > 2:
                    continue
                discovered.add(neighbor)
                self.go_to(cell)
                if self.move_neighbor(direction) is None:
                    if self._observe().seed is not None:
                        self.boundary_report["seed"] = self.views[neighbor].seed
                        return neighbor
                    pending.append(neighbor)
        raise ScanError("起点周围两格内未找到连续红线，请把冒险地图移到目标红线附近")

    @staticmethod
    def _index(x, y, w, h, origin, shape):
        ox, oy = origin
        left, top = max(0, ox - x), max(0, oy - y)
        right, bottom = min(w, ox + shape[1] - x), min(h, oy + shape[0] - y)
        if right <= left or bottom <= top:
            return None
        src = np.s_[top:bottom, left:right]
        dst = np.s_[y-oy+top:y-oy+bottom, x-ox+left:x-ox+right]
        return src, dst

    def _paint(self, view, origin, covered, red=None):
        index = self._index(view.x, view.y, view.w, view.h, origin, covered.shape)
        if index is None:
            return
        src, dst = index
        covered[dst] |= np.unpackbits(view.valid, axis=1, count=view.w)[src].astype(bool)
        if red is not None:
            red[dst] |= np.unpackbits(view.red, axis=1, count=view.w)[src].astype(bool)

    def _update_raster(self):
        """Accumulate the registered observations once, preserving native pixels."""
        fresh = self.views.keys() - self._painted
        if not fresh:
            return
        chunk = 256
        views = [self.views[cell] for cell in fresh]
        left = min(v.x - 12 for v in views) // chunk * chunk
        top = min(v.y - 12 for v in views) // chunk * chunk
        right = max(v.x + v.w + 12 + chunk - 1 for v in views) // chunk * chunk
        bottom = max(v.y + v.h + 12 + chunk - 1 for v in views) // chunk * chunk
        if self._raster_origin is not None:
            ox, oy = self._raster_origin
            h, w = self._covered.shape
            left, top, right, bottom = min(left, ox), min(top, oy), max(right, ox+w), max(bottom, oy+h)
        shape = (bottom - top, right - left)
        if self._raster_origin is None or shape != self._covered.shape:
            covered, red = np.zeros(shape, bool), np.zeros(shape, bool)
            if self._raster_origin is not None:
                region = np.s_[oy-top:oy-top+h, ox-left:ox-left+w]
                covered[region], red[region] = self._covered, self._red
            self._covered, self._red, self._raster_origin = covered, red, (left, top)
        for view in views:
            self._paint(view, self._raster_origin, self._covered, self._red)
            # The thinning kernel also inspects neighbouring pixels.
            for by in range((view.y-44)//chunk, (view.y+view.h+44)//chunk+1):
                for bx in range((view.x-44)//chunk, (view.x+view.w+44)//chunk+1):
                    self._tip_blocks.pop((bx, by), None)
        self._painted.update(fresh)

    def _seed_component(self):
        self._update_raster()
        ox, oy = self._raster_origin
        sx, sy = self.boundary_report["seed"]
        sx, sy = sx-ox, sy-oy
        if not self._red[sy, sx]:
            # Old checkpoints can reproject the original pixel by up to 3 px.
            yy, xx = np.nonzero(self._red[sy-3:sy+4, sx-3:sx+4])
            if not len(xx):
                raise ScanError("起始红线像素已丢失，无法可靠地继续追踪")
            distances = (xx-3)**2 + (yy-3)**2
            nearest = np.flatnonzero(distances == distances.min())
            local = self._red[sy-3:sy+4, sx-3:sx+4].view(np.uint8)
            _, labels = cv2.connectedComponents(local)
            if len(np.unique(labels[yy[nearest], xx[nearest]])) != 1:
                raise ScanError("旧图起始红线像素附近有多个同距的独立笔画")
            i = nearest[0]
            sx, sy = sx + int(xx[i])-3, sy + int(yy[i])-3
        _, _, mask, (x, y, w, h) = cv2.floodFill(
            self._red.view(np.uint8), None, (sx, sy), 0, flags=8 | cv2.FLOODFILL_MASK_ONLY | (1 << 8))
        x1, y1 = max(0, x-10), max(0, y-10)
        x2, y2 = min(self._red.shape[1], x+w+10), min(self._red.shape[0], y+h+10)
        component = np.ascontiguousarray(mask[y1+1:y2+1, x1+1:x2+1])
        return component, self._covered[y1:y2, x1:x2], (ox+x1, oy+y1)

    def _tips(self, component, origin):
        """Thin only previously unseen/changed blocks, then select tips on the seed stroke."""
        ox, oy = self._raster_origin
        cx, cy = origin
        h, w = component.shape
        ends, branches = [], []
        for by in range(cy//256, (cy+h-1)//256+1):
            for bx in range(cx//256, (cx+w-1)//256+1):
                x, y = bx*256, by*256
                core = self._index(x, y, 256, 256, origin, component.shape)
                if core is None or not np.any(component[core[1]]):
                    continue
                if (bx, by) not in self._tip_blocks:
                    rx, ry = max(0, x-ox-44), max(0, y-oy-44)
                    region = self._red[ry:y-oy+300, rx:x-ox+300].view(np.uint8)
                    skeleton, degree = _skeleton(region)
                    cut = np.s_[y-oy-ry:y-oy-ry+256, x-ox-rx:x-ox-rx+256]
                    stroke = skeleton[cut] != 0
                    self._tip_blocks[(bx, by)] = (_centers(stroke & (degree[cut] == 1), x, y),
                                                  _centers(stroke & (degree[cut] >= 3), x, y))
                tips, forks = self._tip_blocks[(bx, by)]
                branches.extend({"x": px, "y": py} for px, py in forks
                                if 0 <= px-cx < w and 0 <= py-cy < h and component[py-cy, px-cx])
                for px, py in tips:
                    if not (0 <= px-cx < w and 0 <= py-cy < h and component[py-cy, px-cx]):
                        continue
                    ax, ay = px-ox, py-oy
                    covered = self._covered[ay-5:ay+6, ax-5:ax+6].all()
                    kind = "gap_or_occlusion" if covered else "coverage_edge"
                    ends.append({"x": px, "y": py, "kind": kind})
        return ends, branches

    @staticmethod
    def _twig_length(end, component, origin, limit):
        x, y = end["x"]-origin[0], end["y"]-origin[1]
        radius = 44 + limit  # Match the halo used when thinning the full stroke.
        left, top = max(0, x-radius), max(0, y-radius)
        skeleton, degree = _skeleton(component[top:y+radius+1, left:x+radius+1])
        root = _short_spur_root(skeleton, degree, x-left, y-top, max_steps=limit)
        return None if root is None else root[1]

    @classmethod
    def _routing_ends(cls, ends, branches, component, origin):
        tips = []
        for end in ends:
            # Nearby branches narrow the check. In a hairpin a long arm can
            # pass near a junction on a different stretch of the stroke.
            if end["kind"] == "gap_or_occlusion":
                near = any(max(abs(end["x"]-b["x"]), abs(end["y"]-b["y"])) <= 10 for b in branches)
                if near and cls._twig_length(end, component, origin, 8) is not None:
                    continue
            tips.append(end)
        return tips

    def _forward_tip(self, ends, component, origin, covered=None):
        """Identify the continuation by connectivity to one side of the original stroke."""
        ox, oy = origin
        direction = self.boundary_report.get("trace_direction")
        if direction is None:
            if len(ends) != 2:
                return None
            # Start at a photographed frontier if possible. Keep the opposite
            # terminus as a permanent return landmark even as later tiles expose it.
            start, target = sorted(ends, key=lambda p: (p["kind"] != "coverage_edge", p["y"], p["x"]))
            sx, sy = self.boundary_report["seed"]
            h, w = component.shape
            # The seed can be on the fat cap of an antialiased stroke beyond
            # its skeleton endpoint. The cut must lie on the actual centerline.
            left, top = max(0, sx-ox-108), max(0, sy-oy-108)
            patch = component[top:min(h, sy-oy+109), left:min(w, sx-ox+109)]
            skeleton, degree = _skeleton(patch)
            yy, xx = np.nonzero((skeleton != 0) & (degree == 2))
            xx, yy = xx + left + ox, yy + top + oy
            clear = np.maximum(abs(xx-sx), abs(yy-sy)) <= 64
            for p in ends:
                clear &= np.maximum(abs(xx-p["x"]), abs(yy-p["y"])) > 12
            if not np.any(clear):
                return None
            xx, yy = xx[clear], yy[clear]
            i = ((xx-sx)**2 + (yy-sy)**2).argmin()
            direction = {"cut": (int(xx[i]), int(yy[i])), "start": (start["x"], start["y"]),
                         "return_end": (target["x"], target["y"])}

        def anchor(name):
            # Resumed mosaics may reproject an antialiased stroke by 1–3 px.
            x, y = direction[name][0]-ox, direction[name][1]-oy
            h, w = component.shape
            if not (0 <= x < w and 0 <= y < h):
                return None
            if component[y, x]:
                return x, y
            left, top = max(0, x-3), max(0, y-3)
            patch = component[top:y+4, left:x+4]
            count, _ = cv2.connectedComponents(patch)
            if count != 2:
                return None
            yy, xx = np.nonzero(patch)
            i = ((xx + left-x)**2 + (yy + top-y)**2).argmin()
            return int(xx[i])+left, int(yy[i])+top

        cut, source, target = (anchor(name) for name in ("cut", "start", "return_end"))
        if cut is None or source is None or target is None:
            return None
        # Cut only the flood-fill scratch mask. The original red pixels stay
        # intact for closure, coverage, export, and the next observation.
        h, w = component.shape
        side = np.zeros((h+2, w+2), np.uint8)
        x, y = cut
        side[1+max(0, y-6):1+min(h, y+7), 1+max(0, x-6):1+min(w, x+7)] = 255
        cv2.floodFill(component, side, source, 0, flags=8 | cv2.FLOODFILL_MASK_ONLY | (1 << 8))
        if side[target[1]+1, target[0]+1] != 0:
            return None
        tips = [p for p in ends if side[p["y"]-oy+1, p["x"]-ox+1] == 1]
        if len(tips) != 1:
            frontiers = [p for p in tips if p["kind"] == "coverage_edge"]
            if len(frontiers) != 1 or covered is None:
                return None
            # A small fully photographed side twig can end inside a map symbol
            # or a painted bend while the same arm has one clear advancing
            # frontier. Never resolve two unphotographed arms by preference.
            for p in tips:
                if p is frontiers[0]:
                    continue
                length = self._twig_length(p, component, origin, 24)
                if p["kind"] != "gap_or_occlusion" or length is None:
                    return None
                x, y = p["x"]-ox, p["y"]-oy
                radius = length + 3
                if min(x, y, w-1-x, h-1-y) < radius or not covered[y-radius:y+radius+1, x-radius:x+radius+1].all():
                    return None
            tips = frontiers
        if "trace_direction" not in self.boundary_report:
            self.boundary_report["trace_direction"] = direction
            self.log(f"从红线端点 {direction['start']} 单向延伸，返回端固定为 {direction['return_end']}。")
        return tips[0]

    @staticmethod
    def _unsupported_points(component, covered, origin):
        supported = cv2.erode(covered.view(np.uint8), np.ones((7, 7), np.uint8))
        yy, xx = np.nonzero((component != 0) & (supported == 0))
        # One real stroke pixel per small block is sufficient to request an
        # overlapping photograph of the unsupported neighbourhood.
        _, first = np.unique((yy//16)*((component.shape[1]+15)//16) + xx//16, return_index=True)
        return [{"x": int(xx[i])+origin[0], "y": int(yy[i])+origin[1], "kind": "coverage_edge"}
                for i in first]

    @staticmethod
    def _summary(analysis, origin):
        def locate(point):
            return dict(point, x=point["x"]+origin[0], y=point["y"]+origin[1])
        return {"status": analysis["status"], "unresolved_components": analysis["unresolved_components"],
                "open_endpoints": [locate(p) for p in analysis["open_endpoints"]],
                "junctions": [locate(p) for p in analysis["junctions"]],
                "short_spurs": [locate(p) for p in analysis["short_spurs"]]}

    def _global_summary(self):
        full = analyze_boundary(None, self._covered, line_mask=self._red, require_interior_coverage=False)
        self.boundary_report["global_topology"] = {
            **self._summary(full, self._raster_origin), "closed_polygons": len(full["closed_polygons"])}

    def _candidates(self, attempted):
        for cell, v in self.views.items():
            for direction in self.directions:
                target = cell[0] + direction[0], cell[1] + direction[1]
                if target in self.views or (cell, direction) in attempted:
                    continue
                x = v.x + self.step_x * direction[0]
                y = v.y + self.step_y * direction[1]
                yield cell, direction, x, y, v.w, v.h

    def _verified_stationary_return(self, error):
        from .resume import _global_pose

        if (self.verify_frame is None or self.grid_cell not in self.grid_bounds
                or self.moves >= self.max_moves or self.rejected_frame is not None):
            return False
        cause = error
        while cause is not None and not str(cause).startswith("无法返回已确认的相邻格"):
            cause = cause.__cause__
        if cause is None:
            return False
        # A failed return must not poison the coordinate of the next planned
        # shot. Prove we are still at a recorded vertex without sending input.
        left, top, right, bottom = self.grid_bounds[self.grid_cell]
        image, covered = self.mosaic._read_region(left, top, right, bottom)
        tile, valid = self._view(self.game.frame())
        try:
            (dx, dy), _ = _global_pose(tile, valid, image, covered)
        except (RegistrationError, ScanError):
            return False
        if max(abs(dx), abs(dy)) > 3:
            return False
        self.x, self.y, self.tile, self.mask = left+dx, top+dy, tile, valid
        return True

    def _try_view(self, cell, direction, attempts):
        try:
            self.go_to(cell)
            reason = self.move_neighbor(direction)
        except ScanError as exc:
            if not self._verified_stationary_return(exc):
                raise
            reason = "return_blocked_at_known_cell"
        attempts.record(cell, direction, reason, len(self.views))
        if reason:
            return None
        self._observe()
        return self.grid_cell

    def _candidate_margin(self, x, y):
        """Clear square radius around a projected point within a candidate view."""
        height, width = self._view_mask.shape
        border = min(x, width-1-x, y, height-1-y)
        if border < 0:
            return border
        return min(border, self._hud_distance[round(y), round(x)] - 1)

    def _travel_distances(self):
        """Count the verified neighbor moves go_to() can actually take."""
        travel_to = {self.grid_cell: 0}
        pending = deque([self.grid_cell])
        while pending:
            source = pending.popleft()
            for other in self.links.get(source, ()):
                if other not in travel_to:
                    travel_to[other] = travel_to[source]+1
                    pending.append(other)
        return travel_to

    @staticmethod
    def _tip_trail(component, origin, px, py):
        """Walk back from this tip only, stopping before an ambiguous branch."""
        ix, iy = px-origin[0], py-origin[1]
        x0, y0 = max(0, ix-68), max(0, iy-68)
        bone, _ = _skeleton(component[y0:iy+69, x0:ix+69])
        x, y = ix-x0, iy-y0
        trail = [(px, py)]
        if not bone[y, x]:
            return trail
        prior = None
        for _ in range(64):
            choices = [other for other in _neighbors(bone, x, y) if other != prior]
            if len(choices) != 1:
                break
            prior, (x, y) = (x, y), choices[0]
            trail.append((x+x0+origin[0], y+y0+origin[1]))
        return trail

    def _next_tip_view(self, ends, component, origin, attempted, visits):
        options = []
        candidates = list(self._candidates(attempted))
        travel_to = self._travel_distances()
        # The HUD mask need not be symmetrical around the native viewport.
        center_x = self.tile.shape[1]/2 - self._view_bounds[0]
        center_y = self.tile.shape[0]/2 - self._view_bounds[1]
        for end in ends:
            px, py = end["x"], end["y"]
            key = next((k for k in visits if max(abs(px-k[0]), abs(py-k[1])) <= 8), (px, py))
            if visits.get(key, 0) >= 2:
                continue
            trail = self._tip_trail(component, origin, px, py)
            tx, ty = trail[min(12, len(trail)-1)]
            vx, vy = px-tx, py-ty
            norm = max(1, np.hypot(vx, vy))
            ahead = min(self.step_x, self.step_y)*0.55
            qx, qy = px + ahead*vx/norm, py + ahead*vy/norm
            for cell, direction, x, y, w, h in candidates:
                if cell not in travel_to:
                    continue
                source = self.views[cell]
                margin = self._candidate_margin(px-x, py-y)
                if margin < 0:
                    continue
                # The same photographed part of the active arm must be visible
                # on both sides of the drag. Center distances use viewport axes,
                # so a wide window doesn't favor horizontal over vertical travel.
                common = [(ax, ay) for ax, ay in trail[::4]
                          if self._candidate_margin(ax-source.x, ay-source.y) >= 0
                          and self._candidate_margin(ax-x, ay-y) >= 0]
                if not common:
                    continue
                # Several archived frames can cover a world pixel. Prefer a
                # source that actually photographed this stroke in its own mask.
                photographed = [(ax, ay) for ax, ay in common
                                if source.red[ay-source.y, (ax-source.x)//8] & (128 >> ((ax-source.x) % 8))]
                tangent = np.array((vx/w, vy/h))
                tangent /= max(1e-9, np.linalg.norm(tangent))
                sx = 2*(px-source.x-center_x)/w
                sy = 2*(py-source.y-center_y)/h
                dx, dy = 2*(px-x-center_x)/w, 2*(py-y-center_y)/h
                cross_before = abs(sx*tangent[1] - sy*tangent[0])
                cross_after = abs(dx*tangent[1] - dy*tangent[0])
                # A tip on the screen rim may stay there for one lateral move.
                # Admit this only when it demonstrably brings the stroke toward
                # center and a clean overlap behind the tip supports the move.
                recenter = (photographed and end["kind"] == "coverage_edge" and not visits.get(key)
                            and cross_before > 0.55 and cross_before-cross_after > 0.25
                            and abs(direction[0]*tangent[0]+direction[1]*tangent[1]) < 0.55
                            and any(self._candidate_margin(ax-x, ay-y) > 6
                                    and self._candidate_margin(ax-source.x, ay-source.y) > 6 for ax, ay in photographed))
                if margin <= 6 and not recenter:
                    continue
                centered = min(np.hypot(2*(ax-x-center_x)/w, 2*(ay-y-center_y)/h)
                               + 0.35*np.hypot(2*(ax-source.x-center_x)/w, 2*(ay-source.y-center_y)/h)
                               for ax, ay in photographed or common)
                forward = self._candidate_margin(qx-x, qy-y)
                travel = travel_to[cell]
                score = (0.5*forward/min(w, h) - centered - 1.25*cross_after - travel*0.27
                         - (0 if photographed else 0.35))
                options.append((score, key, cell, direction, end["kind"] == "coverage_edge"))
        if not options:
            return None
        _, key, cell, direction, edge = max(options)
        return key, cell, direction, edge

    def _next_fill_view(self, remaining, origin, attempted, travel_to):
        best, choice = 0, None
        for cell, direction, x, y, w, h in self._candidates(attempted):
            if cell not in travel_to:
                continue
            index = self._index(x, y, w, h, origin, remaining.shape)
            if index:
                source, target = index
                hits = np.count_nonzero(remaining[target] & self._view_mask[source])
                score = hits / (1 + 0.4 * travel_to[cell])
                if score > best:
                    best, choice = score, (cell, direction)
        return choice

    def _fill(self, inside, covered, origin):
        attempts = _ViewAttempts("fill", self.boundary_report, self.directions)
        last_reported = None
        while True:
            remaining = inside & ~covered
            count = int(np.count_nonzero(remaining))
            self.boundary_report.update(interior_unobserved_pixels=count, interior_unobserved_after_fill=count)
            if not count:
                return
            filled = len(self.boundary_report["fill_cells"])
            if filled % 10 == 0 and last_reported != filled:
                self.log(f"补拍进度：已补 {filled} 格，圈内剩余 {count:,} 个像素。")
                last_reported = filled
            travel_to = self._travel_distances()
            for excluded in attempts.exclusions():
                choice = self._next_fill_view(remaining, origin, excluded, travel_to)
                if choice is not None:
                    break
            if choice is None:
                raise ScanError(f"红线已闭合，内部仍有 {count:,} 个未拍到且相邻视口无法到达的像素")
            target = self._try_view(*choice, attempts)
            if target is not None:
                self._paint(self.views[target], origin, covered)
                self.boundary_report["fill_cells"].append(target)

    def run(self):
        self.begin()
        seed_cell = self._seek_seed()
        self.boundary_report["phase"] = "trace"
        self.log(f"在格 {seed_cell} 确认起始红线，检查它的连续走向。")
        self.boundary_report["boundary_cells"].append(seed_cell)
        attempts = _ViewAttempts("trace", self.boundary_report, self.directions)
        visits = {}
        turn = 0
        resume = getattr(self, "resume_seed_cell", None) is not None
        while True:
            component, covered, origin = self._seed_component()
            # Native contours are a cheap gate: even a single-pixel closure
            # can create a hole. Never close a gap or downsample away a stroke.
            analysis = None
            if (resume and turn == 0) or _large_holes(component):
                analysis = analyze_boundary(None, covered, line_mask=component, require_interior_coverage=False)
                self.boundary_report.update(self._summary(analysis, origin))
                if analysis["status"] == "closed" and len(analysis["closed_polygons"]) == 1:
                    # Confirm that this is the same geographical loop on which
                    # travel started, including its fixed return landmark.
                    anchors = self.boundary_report.get("trace_direction",
                                                       {"seed": self.boundary_report["seed"]})
                    contour = np.asarray(analysis["closed_polygons"][0]["points"], np.int32)
                    for name, (px, py) in anchors.items():
                        distance = cv2.pointPolygonTest(contour, (float(px-origin[0]), float(py-origin[1])), True)
                        if abs(distance) > 12:
                            self.boundary_report["status"] = "unverified"
                            raise ScanError(f"检测到闭环，但初始红线位置 {name} 不在该环线上")
                    break
            if analysis is None:
                ends, branches = self._tips(component, origin)
                self.boundary_report.update(status="open", open_endpoints=ends, junctions=branches, unresolved_components=1)
            else:
                ends, branches = self.boundary_report["open_endpoints"], self.boundary_report["junctions"]
            if not ends and not branches and analysis is not None:
                # A geometrically closed line can still touch the very edge
                # of camera coverage. Reobserve only those unsupported pixels.
                targets = self._unsupported_points(component, covered, origin)
            else:
                tip = self._forward_tip(self._routing_ends(ends, branches, component, origin), component, origin, covered)
                targets = [tip] if tip is not None else []
            turn += 1
            for excluded in attempts.exclusions():
                choice = self._next_tip_view(targets, component, origin, excluded, visits)
                if choice is not None:
                    break
            if choice is None:
                if analysis is None:
                    analysis = analyze_boundary(None, covered, line_mask=component, require_interior_coverage=False)
                    self.boundary_report.update(self._summary(analysis, origin))
                self._global_summary()
                if len(targets) == 1 and targets[0]["kind"] == "coverage_edge":
                    tip = targets[0]
                    raise ScanError(f"红线仍有开口，前进端 ({tip['x']}, {tip['y']}) 位于已拍范围边缘，"
                                    "现有相邻机位无法继续观察该端点")
                raise ScanError("起始红线仍有开口或未解决的分叉，未进入内部填充")
            point, cell, direction, edge = choice
            target = self._try_view(cell, direction, attempts)
            if target is not None:
                visits[point] = visits.get(point, 0) + 1
                self.boundary_report["boundary_cells"].append(target)
                if not edge:
                    self.boundary_report["gap_visits"].append({"point": point, "cell": target})

        points = np.asarray(analysis["closed_polygons"][0]["points"], np.int32)
        interior = analysis["interior_mask"]
        covered = covered.copy()
        self.boundary_report.update(phase="fill", polygon_map_pixels=(points + origin).tolist(),
                                    closure_after_views=len(self.views),
                                    interior_pixels=int(np.count_nonzero(interior)),
                                    interior_unobserved_before_fill=int(np.count_nonzero(interior & ~covered)))
        self.log("起始红线已经闭合，开始补拍多边形内部。")
        self._fill(interior, covered, origin)
        self._global_summary()
        self.boundary_report["phase"] = "complete"
        self.finished = True
