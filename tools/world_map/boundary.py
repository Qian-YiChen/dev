"""Measure native-pixel red map strokes and their topology without bridging gaps."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _supported_red(strong, weak):
    """Keep warm crossing pixels only between two collinear native red strokes."""
    # Check short directional corridors only at real, coloured pixels next to
    # the strong signal. The test does not fill any pixel absent from weak.
    nearby = cv2.dilate(strong.view(np.uint8), np.ones((7, 7), np.uint8))
    yy, xx = np.nonzero(weak & ~strong & (nearby != 0))
    if not len(xx):
        return strong
    padded = np.pad(strong, 7)
    y, x = yy + 7, xx + 7
    keep = np.zeros(len(xx), bool)
    for vx, vy in ((1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1)):
        scale = max(abs(vx), abs(vy))
        both = np.ones(len(xx), bool)
        for sign in (-1, 1):
            close = np.zeros(len(xx), bool)
            tail = np.zeros(len(xx), np.uint8)
            for step in range(1, 8):
                dx, dy = round(vx * step / scale), round(vy * step / scale)
                hit = padded[y + sign * dy, x + sign * dx]
                if step <= 3:
                    close |= hit
                if step >= 3:
                    tail += hit
            both &= close & (tail >= 4)
        keep |= both
    strong[yy[keep], xx[keep]] = True
    return strong


def _red_ridges(image, coverage):
    if image.ndim != 3 or image.shape[2] not in (3, 4) or image.dtype != np.uint8:
        raise ValueError("红线检测需要原分辨率 8 位 BGR 或 BGRA 地图。")
    h, w = image.shape[:2]
    if coverage is not None and coverage.shape != (h, w):
        raise ValueError("覆盖蒙版尺寸与地图不一致。")
    result = np.zeros((h, w), bool)
    # A typical maximum-zoom stroke has a 2-4 px red core over a broad,
    # translucent tint. A chroma top-hat removes broad roofs, shaded polygons
    # and slowly varying terrain before the red hue check.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    for y in range(0, h, 512):
        stop = min(h, y + 512)
        # The 11px opening needs a 10px halo; a directional tail can
        # consult strong evidence another 7px from the crossing pixel.
        start_roi, end_roi = max(0, y - 18), min(h, stop + 18)
        roi = image[start_roi:end_roi, :, :3]
        b, g, r = cv2.split(roi)
        chroma = cv2.subtract(r, cv2.max(g, b))
        hue = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 0]
        contrast = cv2.morphologyEx(chroma, cv2.MORPH_TOPHAT, kernel)
        warm = (r >= 65) & (chroma >= 34) & (cv2.subtract(r, b) >= 42)
        if image.shape[2] == 4:
            warm &= image[start_roi:end_roi, :, 3] > 0
        if coverage is not None:
            warm &= coverage[start_roi:end_roi].astype(bool, copy=False)
        # Accept a weak pixel at a crossing only when strong red pixels
        # on both sides support the same stroke.
        red = warm & ((hue <= 11) | (hue >= 171)) & (contrast >= 22)
        weak = warm & ((hue <= 15) | (hue >= 171)) & (contrast >= 10)
        red = _supported_red(red, weak)
        result[y:stop] = red[y - start_roi : stop - start_roi]
    if image.shape[2] == 4:
        result &= image[:, :, 3] > 0
    if coverage is not None:
        result &= coverage.astype(bool, copy=False)
    return result


def red_line_mask(image, coverage=None):
    """Return an H×W boolean mask of thin, extended native red-map strokes."""
    signal = _red_ridges(image, coverage)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(signal.view(np.uint8))
    keep = (np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= 68) & (
        stats[:, cv2.CC_STAT_AREA] >= 64
    )
    keep[0] = False
    return keep[labels]


def _thin_patch(component):
    """Zhang–Suen thinning preserves connectivity; padding protects image-edge endpoints."""
    padded = np.pad(component.astype(np.uint8), 1)
    center = padded[1:-1, 1:-1]
    n, ne, e, se = padded[:-2, 1:-1], padded[:-2, 2:], padded[1:-1, 2:], padded[2:, 2:]
    s, sw, west, nw = padded[2:, 1:-1], padded[2:, :-2], padded[1:-1, :-2], padded[:-2, :-2]
    neighbours = (n, ne, e, se, s, sw, west, nw)
    for _ in range(20):
        removed = 0
        for phase in (0, 1):
            count = n + ne + e + se + s + sw + west + nw
            runs = np.zeros_like(center)
            for current, following in zip(neighbours, (*neighbours[1:], n), strict=True):
                runs += (current == 0) & (following != 0)
            condition = (
                (n * e * s == 0) & (e * s * west == 0) if phase == 0 else (n * e * west == 0) & (n * s * west == 0)
            )
            erase = (center != 0) & (count >= 2) & (count <= 6) & (runs == 1) & condition
            removed += np.count_nonzero(erase)
            center[erase] = 0
        if not removed:
            break
    # A diagonal adjacent to a cardinal step is a redundant graph edge at a bend.
    degree = n + e + s + west
    for diagonal, a, b in ((ne, n, e), (se, e, s), (sw, s, west), (nw, west, n)):
        degree += diagonal & (a == 0) & (b == 0)
    return center.copy(), degree


def _skeleton(component):
    if component.size <= 1_500_000:
        return _thin_patch(component)
    skeleton, degree = np.zeros_like(component), np.zeros_like(component)
    h, w = component.shape
    # A narrow boundary may wrap a very large source image. Thin only populated
    # bands with a halo wider than the 20 thinning passes plus their neighbours.
    for y in range(0, h, 128):
        end = min(y + 128, h)
        x, _, box_w, _ = cv2.boundingRect(component[y:end])
        if not box_w:
            continue
        left, right = max(0, x - 44), min(w, x + box_w + 44)
        top, bottom = max(0, y - 44), min(h, end + 44)
        s, d = _thin_patch(component[top:bottom, left:right])
        core = np.s_[y - top : end - top, x - left : x + box_w - left]
        skeleton[y:end, x : x + box_w] = s[core]
        degree[y:end, x : x + box_w] = d[core]
    return skeleton, degree


def _centers(mask, x, y):
    # Connected junction pixels can describe one physical branch point.
    count, _, _, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [(x + round(centroids[i][0]), y + round(centroids[i][1])) for i in range(1, count)]


def _large_holes(component):
    contours, hierarchy = cv2.findContours(component, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    return [c for c, level in zip(contours, hierarchy[0], strict=True)
            if level[3] >= 0 and cv2.contourArea(c) >= 750]


def _neighbors(skeleton, x, y):
    """Follow the same graph edges that _thin_patch counted in its degree image."""
    h, w = skeleton.shape
    for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        nx, ny = x + dx, y + dy
        if (0 <= nx < w and 0 <= ny < h and skeleton[ny, nx]
                and not (dx and dy and (skeleton[y, nx] or skeleton[ny, x]))):
            yield nx, ny


_MAX_TWIG_STEPS = 8


def _short_spur_root(skeleton, degree, x, y, max_steps=_MAX_TWIG_STEPS, *, max_span=None):
    """Return the first junction and actual path length for a short terminal twig."""
    if degree[y, x] != 1:
        return None
    prior = None
    left = right = x
    top = bottom = y
    for steps in range(max_steps + 1):
        if max_span is not None:
            left, right = min(left, x), max(right, x)
            top, bottom = min(top, y), max(bottom, y)
            if max(right-left, bottom-top) > max_span:
                return None
        if degree[y, x] >= 3:
            return (x, y), steps
        choices = [point for point in _neighbors(skeleton, x, y) if point != prior]
        if len(choices) != 1:
            return None
        prior, (x, y) = (x, y), choices[0]
    return None


def _short_ring_spurs(skeleton, degree, branches):
    """Verify short terminal twigs attach to one substantial cycle in the photographed stroke."""
    yy, xx = np.nonzero((skeleton != 0) & (degree == 1))
    tips = list(zip(xx.tolist(), yy.tolist(), strict=True))
    limit = _MAX_TWIG_STEPS
    # Only the verified-ring path may admit a longer folded twig. One in
    # the native captures took 16 graph steps in an 11-by-9 pixel span.
    twigs = [_short_spur_root(skeleton, degree, *p, max_steps=2*limit, max_span=12) for p in tips]
    if not all(twigs):
        return []

    # Peel leaves on the original graph. Two tiny twigs can share a short stem.
    # Limit its length as well, so a long Y-shaped side path cannot masquerade
    # as two valid short terminal twigs. No pixels are added to complete a gap.
    parents = {}
    leaves = set(tips)
    for _ in range(3 * limit):
        if not leaves:
            break
        for x, y in leaves:
            forward = [p for p in _neighbors(skeleton, x, y) if p not in parents]
            if len(forward) != 1 or forward[0] in leaves:
                return []
            parents[x, y] = forward[0]
        candidates = {parents[p] for p in leaves}
        leaves = {p for p in candidates if sum(q not in parents for q in _neighbors(skeleton, *p)) == 1}
    if leaves:
        return []
    lengths = []
    for (x, y), (junction, twig_length) in zip(tips, twigs, strict=True):
        p = junction
        stem_length = 0
        while p in parents:
            p = parents[p]
            stem_length += 1
        if stem_length > 2 * limit or max(abs(p[0]-junction[0]), abs(p[1]-junction[1])) > limit:
            return []
        lengths.append((x, y, twig_length + stem_length))

    core = skeleton.copy()
    for x, y in parents:
        core[y, x] = 0
    contours, hierarchy = cv2.findContours(core, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    # The thinned stroke can have small pixel knots at turns. Each residual
    # hole wider than one such knot counts as a separate cycle.
    rings = [c for c, level in zip(contours, hierarchy[0], strict=True)
             if level[3] >= 0 and max(cv2.boundingRect(c)[2:]) > limit]
    if len(rings) != 1 or cv2.contourArea(rings[0]) < 750:
        return []
    if any(abs(cv2.pointPolygonTest(rings[0], p, True)) > limit for p in branches if p not in parents):
        return []
    return lengths


def analyze_boundary(image, coverage=None, *, line_mask=None, require_interior_coverage=True):
    """Trace isolated closed loops, without inferring which one bounds the entire world."""
    if line_mask is None:
        line_mask = _red_ridges(image, coverage)
    if line_mask.ndim != 2:
        raise ValueError("红线蒙版需要单通道。")
    if coverage is None:
        coverage = image[:, :, 3] > 0 if image is not None and image.shape[2] == 4 else np.ones(line_mask.shape, bool)
    if coverage.shape != line_mask.shape:
        raise ValueError("红线与覆盖蒙版尺寸不一致。")
    coverage = coverage.astype(bool, copy=False)
    if image is not None and image.shape[2] == 4:
        coverage = coverage & (image[:, :, 3] > 0)
    raster = (line_mask.astype(bool, copy=False) & coverage).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raster)
    boundary = np.zeros_like(raster)
    interior = np.zeros_like(raster)
    polygons, endpoints, junctions, short_spurs = [], [], [], []
    rejected, open_components = 0, 0
    height, width = raster.shape
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if max(w, h) < 68 or area < 64:
            continue
        region = np.s_[y : y + h, x : x + w]
        component = (labels[region] == i).astype(np.uint8)
        skeleton, degree = _skeleton(component)
        length = np.count_nonzero(skeleton)
        if length < 65 or area / length > 6.8:
            continue
        boundary[region] |= component
        end = _centers((skeleton != 0) & (degree == 1), x, y)
        branch = _centers((skeleton != 0) & (degree >= 3), x, y)
        holes = _large_holes(component) if bool(end) == bool(branch) else []
        if end and branch and len(holes) == 1:
            spurs = _short_ring_spurs(skeleton, degree, [(bx-x, by-y) for bx, by in branch])
            if spurs:
                short_spurs.extend({"x": x+px, "y": y+py, "component": i, "length_pixels": length}
                                   for px, py, length in spurs)
                end, branch = [], []
        for px, py in end:
            if min(px, py, width - px - 1, height - py - 1) <= 5:
                kind = "image_edge"
            elif not coverage[py - 5 : py + 6, px - 5 : px + 6].all():
                kind = "coverage_edge"
            else:
                kind = "gap_or_occlusion"
            endpoints.append({"x": px, "y": py, "kind": kind, "component": i})
        junctions.extend({"x": px, "y": py, "component": i} for px, py in branch)
        if end or branch:
            open_components += 1
            continue
        edge_pad = 3
        if min(x, y, width - x - w, height - y - h) < edge_pad:
            rejected += 1
            continue
        neighborhood = coverage[y - edge_pad : y + h + edge_pad, x - edge_pad : x + w + edge_pad].astype(np.uint8)
        supported = cv2.erode(neighborhood, np.ones((7, 7), np.uint8))[edge_pad : edge_pad + h, edge_pad : edge_pad + w]
        if not supported[component != 0].all():
            rejected += 1
            continue
        if len(holes) != 1:
            rejected += 1
            continue
        hole = holes[0]
        enclosed = np.zeros_like(component)
        cv2.drawContours(enclosed, [hole], -1, 1, cv2.FILLED)
        enclosed[component != 0] = 0
        enclosed_area = int(enclosed.sum())
        covered_area = int(np.count_nonzero(coverage[region] & (enclosed != 0)))
        if require_interior_coverage and covered_area != enclosed_area:
            rejected += 1
            continue
        interior[region] |= enclosed
        pts = cv2.approxPolyDP(hole, 0.75, True).reshape(-1, 2) + np.array([x, y])
        polygons.append(
            {
                "component": i,
                "points": pts.tolist(),
                "area_pixels": enclosed_area,
                "covered_interior_pixels": covered_area,
                "bbox": [x, y, w, h],
            }
        )
    for poly in polygons:
        point = tuple(map(float, poly["points"][0]))
        parents = [
            outer["component"]
            for outer in polygons
            if outer["area_pixels"] > poly["area_pixels"]
            and cv2.pointPolygonTest(np.asarray(outer["points"], np.int32), point, False) > 0
        ]
        poly["enclosing_components"] = parents
        poly["position"] = "nested" if parents else "outermost_observed"
    interior[boundary != 0] = 0
    unresolved = bool(open_components or rejected)
    status = ("mixed" if unresolved else "closed") if polygons else ("open" if unresolved else "none")
    return {
        "status": status,
        "boundary_mask": boundary.view(bool),
        "interior_mask": interior.view(bool),
        "closed_polygons": polygons,
        "open_endpoints": endpoints,
        "junctions": junctions,
        "short_spurs": short_spurs,
        "unresolved_components": rejected + open_components,
    }


def overview(image, boundary, endpoints):
    """Show the measured stroke and where it runs out of photographed terrain."""
    height, width = boundary.shape
    scale = min(1.0, 1000 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    preview = cv2.resize(image[:, :, :3], size, interpolation=cv2.INTER_AREA)
    # Thin native strokes should remain visible when inspecting a large map at a glance.
    ink = cv2.resize(boundary.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA)
    preview[cv2.dilate(ink, np.ones((3, 3), np.uint8)) > 0] = (50, 55, 255)
    edges = [end for end in endpoints if end["kind"] in {"coverage_edge", "image_edge"}]
    for number, end in enumerate(edges, 1):
        x, y = round(end["x"] * scale), round(end["y"] * scale)
        cv2.circle(preview, (x, y), 8, (255, 235, 0), 2, cv2.LINE_AA)
        cv2.putText(preview, str(number), (min(x + 11, size[0] - 18), max(y, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 235, 0), 2, cv2.LINE_AA)
    return preview


def main():
    parser = argparse.ArgumentParser(description="在原分辨率地图上检查已覆盖的红线与闭环。")
    parser.add_argument("image", type=Path)
    parser.add_argument("--coverage", type=Path, help="非零为已拍区域的单通道 PNG；BGRA 图默认使用自身透明层。")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    image = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        parser.error(f"无法读取地图 {args.image}")
    coverage = None
    if args.coverage:
        coverage = cv2.imdecode(np.fromfile(args.coverage, np.uint8), cv2.IMREAD_GRAYSCALE)
        if coverage is None:
            parser.error(f"无法读取覆盖蒙版 {args.coverage}")
        if image.ndim == 3 and image.shape[2] == 4:
            coverage = (coverage > 0) & (image[:, :, 3] > 0)
    result = analyze_boundary(image, coverage)
    boundary, inside = result.pop("boundary_mask"), result.pop("interior_mask")
    preview = image[:, :, :3].copy()
    preview[boundary] = (224, 60, 252)
    for end in result["open_endpoints"]:
        cv2.circle(preview, (end["x"], end["y"]), 6, (255, 230, 10), 2)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, array in (
        ("boundary-mask.png", boundary.astype(np.uint8) * 255),
        ("boundary-interior.png", inside.astype(np.uint8) * 255),
        ("boundary-preview.png", preview),
        ("boundary-overview.png", overview(image, boundary, result["open_endpoints"])),
    ):
        ok, encoded = cv2.imencode(".png", array)
        if not ok:
            raise RuntimeError(f"无法写入 {name}")
        encoded.tofile(args.out / name)
    result["boundary_pixels"] = int(boundary.sum())
    result["interior_pixels"] = int(inside.sum())
    (args.out / "boundary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"红线状态 {result['status']}，闭环 {len(result['closed_polygons'])}，开放端 {len(result['open_endpoints'])}。"
    )


if __name__ == "__main__":
    main()
