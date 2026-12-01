"""Index visible world-map icons using labelled examples at the game's native UI scale."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_CATALOG = Path(__file__).resolve().parents[2] / "user_data/world_map/markers"
MATCH_THRESHOLD = 0.90


def _read_png(path, flags):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"无法读取图片 {path}")
    return image


def _select_icon(image):
    """Zoom into a large map by selecting regions, then select the icon at 1:1."""
    left = top = 0
    region = image
    try:
        while True:
            height, width = region.shape[:2]
            scale = min(1, 1280 / width, 720 / height)
            title = "Select icon tightly, then Enter" if scale == 1 else "Select a smaller map area, then Enter"
            preview = region if scale == 1 else cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            x, y, w, h = cv2.selectROI(title, preview, showCrosshair=True, fromCenter=False)
            cv2.destroyWindow(title)
            if not w or not h:
                raise ValueError("已取消点位框选")
            x, y, w, h = (round(n / scale) for n in (x, y, w, h))
            w, h = min(w, width - x), min(h, height - y)
            left += x
            top += y
            if scale == 1:
                return left, top, w, h
            if w == width and h == height:
                raise ValueError("请框选更小的地图区域")
            region = region[y:y + h, x:x + w]
    finally:
        cv2.destroyAllWindows()


def save_example(image, catalog_dir, kind, label, box, *, coverage=None, detail_image=None, source_name=None,
                 icon_mask=None):
    """Save the original icon pixels and a foreground mask in the local catalogue."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", kind):
        raise ValueError("类型使用小写字母、数字、下划线或短横线")
    if not label.strip():
        raise ValueError("请填写点位类别的显示名称")
    x, y, w, h = box
    ih, iw = image.shape[:2]
    if min(w, h) < 6 or max(w, h) > 192 or min(x, y) < 0 or x + w > iw or y + h > ih:
        raise ValueError("请在截图内紧贴图标框选，每条边应为 6–192 像素")
    if coverage is not None:
        coverage = np.asarray(coverage, dtype=bool)
        if coverage.shape != (ih, iw) or not coverage[y:y + h, x:x + w].all():
            raise ValueError("图标框须完全位于已观察、未被界面遮挡的有效区域")
    metadata = {}
    if detail_image is not None:
        detail_path = Path(detail_image)
        data = detail_path.read_bytes()
        if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
            raise ValueError("无法解码用于核对点位身份的详情截图")
        metadata["detail_image"] = {"name": detail_path.name, "sha256": hashlib.sha256(data).hexdigest()}
    if metadata and source_name:
        metadata.update(source_image=Path(source_name).name, source_rect=list(box))
    icon = image[y:y + h, x:x + w].copy()
    if icon.std(axis=(0, 1)).max() < 8:
        raise ValueError("样本没有足够的图案细节，请检查框选区域")
    # Learn which pixels belong to the icon using the map just outside the box.
    # Retain one pixel of boundary detail around the estimated silhouette.
    has_context = x >= 3 and y >= 3 and x + w + 3 <= iw and y + h + 3 <= ih
    if icon_mask is not None:
        alpha = np.asarray(icon_mask) != 0
        if alpha.shape != (h, w) or np.count_nonzero(alpha) < 8:
            raise ValueError("节点差分蒙版尺寸或前景不正确。")
        icon = np.dstack((icon, alpha.astype(np.uint8) * 255))
        metadata["mask_source"] = "same_camera_filter_difference"
    elif has_context and (coverage is None or coverage[y - 3:y + h + 3, x - 3:x + w + 3].all()):
        context = image[y - 3:y + h + 3, x - 3:x + w + 3]
        mask = np.zeros(context.shape[:2], np.uint8)
        cv2.grabCut(context, mask, (3, 3, w, h), None, None, 3, cv2.GC_INIT_WITH_RECT)
        foreground = (mask[3:3 + h, 3:3 + w] % 2).astype(np.uint8)
        foreground = cv2.dilate(foreground, np.ones((3, 3), np.uint8)).astype(bool)
        if 0.25 <= foreground.mean() <= 0.97 and icon[foreground].std(axis=0).max() >= 8:
            icon = np.dstack((icon, foreground.astype(np.uint8) * 255))
    path = _store_icon(icon, catalog_dir, kind, label)
    if metadata:
        info = path.with_suffix(".json")
        info.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _store_icon(icon, catalog_dir, kind, label, *, name=None):
    directory = Path(catalog_dir) / kind
    directory.mkdir(parents=True, exist_ok=True)
    label_file = directory / "label.txt"
    if label_file.exists() and label_file.read_text(encoding="utf-8").strip() != label.strip():
        raise ValueError(f"该类型已有不同显示名称，请沿用 {label_file} 的名称")
    digest = hashlib.sha256(icon.tobytes()).hexdigest()[:16]
    destination = directory / f"{name or digest}.png"
    success, encoded = cv2.imencode(".png", icon)
    if not success:
        raise ValueError("图标 PNG 编码失败")
    encoded.tofile(destination)
    label_file.write_text(label.strip() + "\n", encoding="utf-8")
    return destination


def _peaks(image, icon, coverage=None):
    template = np.ascontiguousarray(icon[:, :, :3])
    mask = icon[:, :, 3].copy() if icon.shape[2] == 4 else None
    selected = template[mask != 0] if mask is not None else template.reshape(-1, 3)
    if len(selected) < 6 or selected.std(axis=0).max() < 5:
        raise ValueError("点位模板缺少足够的有效图案像素")
    h, w = template.shape[:2]
    limit_y, limit_x = image.shape[0] - h + 1, image.shape[1] - w + 1
    # Overlap the input blocks by the footprint of the template. Every possible
    # top-left origin is searched exactly once, including across block boundaries.
    for y in range(0, limit_y, 1024):
        for x in range(0, limit_x, 1024):
            if coverage is not None and not coverage[y:min(y + 1024, limit_y), x:min(x + 1024, limit_x)].any():
                continue
            block = image[y:min(y + 1024, limit_y) + h - 1, x:min(x + 1024, limit_x) + w - 1]
            scores = cv2.matchTemplate(block, template, cv2.TM_CCOEFF_NORMED, mask=mask)
            scores[~np.isfinite(scores) | (scores > 1.001)] = -1
            hits = (scores >= MATCH_THRESHOLD) & (scores == cv2.dilate(scores, np.ones((5, 5), np.uint8)))
            for row, col in zip(*np.nonzero(hits), strict=False):
                patch = block[row:row + h, col:col + w]
                observed = patch[mask != 0] if mask is not None else patch.reshape(-1, 3)
                # Contrasting locked/active variants can have the same outline.
                if np.abs(observed.astype(np.int16) - selected).mean() <= 32:
                    yield int(x + col), int(y + row), min(1.0, float(scores[row, col]))


def _legend_peaks(image, icon, coverage=None):
    """Cheap colour anchors reject terrain before testing the complete masked icon."""
    h, w = icon.shape[:2]
    max_y, max_x = image.shape[0] - h + 1, image.shape[1] - w + 1
    if min(max_y, max_x) <= 0:
        return
    alpha = icon[:, :, 3] >= 225
    rows, cols = np.nonzero(alpha)
    if len(rows) < 10:
        return
    colors = icon[rows, cols, :3].astype(np.int16)
    interior = cv2.erode(alpha.astype(np.uint8), np.ones((3, 3), np.uint8))[rows, cols]
    first = np.ptp(colors, axis=1) + np.abs(colors.mean(axis=1) - 125) * 0.4 + interior * 30
    anchor = int(np.argmax(first))
    separation = np.full(len(rows), np.inf)
    anchors = []
    for _ in range(7):
        ax, ay, color = int(cols[anchor]), int(rows[anchor]), colors[anchor]
        anchors.append((ax, ay, color))
        dist = (np.abs(colors - color).max(axis=1) / 128
                + np.hypot((cols - ax) / w, (rows - ay) / h))
        separation = np.minimum(separation, dist)
        anchor = int(np.argmax(separation + interior * 0.15))
    channel = int(np.argmax(np.ptp(colors, axis=0)))
    dark = int(np.argmin(colors[:, channel] - interior.astype(int) * 12))
    light = int(np.argmax(colors[:, channel] + interior.astype(int) * 12))
    contrast = int(colors[light, channel] - colors[dark, channel])
    # A reference with only a few pixels can be matched by almost any terrain.
    reference = colors.astype(np.float32)
    centered_ref = reference - reference.mean(axis=0)
    ref_energy = np.sum(centered_ref * centered_ref)
    if ref_energy < 1:
        return
    ax, ay, color = anchors[0]
    for by in range(0, max_y, 768):
        for bx in range(0, max_x, 768):
            bh, bw = min(768, max_y - by), min(768, max_x - bx)
            visible_origins = None if coverage is None else coverage[by:by + bh, bx:bx + bw]
            if visible_origins is not None and not visible_origins.any():
                continue
            probe = image[by + ay:by + ay + bh, bx + ax:bx + ax + bw]
            candidates = cv2.inRange(probe, (color - 60).astype(float), (color + 60).astype(float))
            if visible_origins is not None:
                candidates[~visible_origins] = 0
            yy, xx = np.nonzero(candidates)
            yy += by
            xx += bx
            observed_light = image[yy + rows[light], xx + cols[light], channel].astype(np.int16)
            observed_dark = image[yy + rows[dark], xx + cols[dark], channel]
            visible = observed_light - observed_dark > max(8, contrast * 0.28)
            yy, xx = yy[visible], xx[visible]
            misses = np.zeros(len(xx), dtype=np.uint8)
            for dx, dy, rgb in anchors[1:]:
                if not len(xx):
                    break
                misses += (np.abs(image[yy + dy, xx + dx].astype(np.int16) - rgb) > 60).any(axis=1)
                valid = misses <= 1
                yy, xx = yy[valid], xx[valid]
                misses = misses[valid]
            for start in range(0, len(xx), 64):
                xs, ys = xx[start:start + 64], yy[start:start + 64]
                sample = image[ys[:, None] + rows, xs[:, None] + cols].astype(np.float32)
                mae = np.abs(sample - reference).mean(axis=(1, 2))
                sample -= sample.mean(axis=1, keepdims=True)
                energy = np.maximum(np.sum(sample * sample, axis=(1, 2)), 1)
                scores = np.sum(sample * centered_ref, axis=(1, 2)) / np.sqrt(energy * ref_energy)
                for i in np.flatnonzero((scores >= 0.87) & (mae <= 30)):
                    yield int(xs[i]), int(ys[i]), min(1.0, float(scores[i]))


def _same_location(a, b):
    return (abs(a["x"] - b["x"]) < min(a["rect"][2], b["rect"][2]) * 0.45
            and abs(a["y"] - b["y"]) < min(a["rect"][3], b["rect"][3]) * 0.45)


def _draw_labels(image, points):
    result = image.copy()
    font = None
    for name in ("msyh.ttc", "C:/Windows/Fonts/msyh.ttc", "NotoSansCJK-Regular.ttc"):
        try:
            font = ImageFont.truetype(name, size=14)
            break
        except OSError:
            continue
    for p in points:
        x, y, w, h = p["rect"]
        color = (16, 225, 255) if p["type"].startswith("teleport") else (160, 248, 160)
        cv2.rectangle(result, (x, y), (x + w - 1, y + h - 1), color, 2)
        text = f'{p["label"] if font else p["type"]} {p["id"].rsplit("-", 1)[1]}'
        chosen = font or ImageFont.load_default()
        left, top, right, bottom = chosen.getbbox(text)
        badge = Image.new("RGB", (right - left + 6, bottom - top + 4), (30, 35, 36))
        ImageDraw.Draw(badge).text((3 - left, 2 - top), text, font=chosen, fill=color[::-1])
        bh, bw = badge.height, badge.width
        bx = max(0, min(result.shape[1] - bw, x))
        by = max(0, min(result.shape[0] - bh, y - bh if y >= bh else y + h))
        bh, bw = min(bh, result.shape[0] - by), min(bw, result.shape[1] - bx)
        result[by:by + bh, bx:bx + bw] = np.asarray(badge)[:bh, :bw, ::-1]
    return result


def annotate_map(image, catalog_dir=DEFAULT_CATALOG, *, pixel_scale=1.0, coverage=None):
    """Return a labelled BGR copy and JSON-serializable coordinates on the original."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("底图必须是非空的 BGR uint8 图像")
    if not math.isfinite(pixel_scale) or pixel_scale <= 0:
        raise ValueError("图标缩放比例必须是正数")
    if coverage is not None:
        coverage = np.asarray(coverage, dtype=bool)
        if coverage.shape != image.shape[:2]:
            raise ValueError("点位覆盖蒙版与地图尺寸不一致")
    categories, candidates, calibrations = {}, [], {}
    for path in sorted(Path(catalog_dir).glob("*/*.png")):
        kind = path.parent.name
        label_file = path.parent / "label.txt"
        label = label_file.read_text(encoding="utf-8").strip() if label_file.exists() else kind
        icon = _read_png(path, cv2.IMREAD_UNCHANGED)
        if icon.ndim != 3 or icon.shape[2] not in (3, 4) or icon.dtype != np.uint8:
            raise ValueError(f"点位样本必须是彩色或带透明度的 8 位 PNG：{path}")
        categories[kind] = label
        key = f"{kind}/{path.stem}"
        info_path = path.with_suffix(".json")
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
        if info:
            calibrations[key] = info
        is_legend = path.stem == "legend" and icon.shape[2] == 4
        if is_legend:
            scales = np.arange(0.75, 2.126, 0.125)
        elif kind == "star_node":
            scales = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35)
        else:
            scales = (1,)
        for factor in scales:
            scale = pixel_scale * factor
            search = _legend_peaks if is_legend or (kind == "star_node" and icon.shape[2] == 4 and factor != 1) else _peaks
            w, h = (max(1, round(n * scale)) for n in reversed(icon.shape[:2]))
            if min(h, w) < 6 or h > image.shape[0] or w > image.shape[1]:
                continue
            variant = cv2.resize(icon, (w, h), interpolation=cv2.INTER_LINEAR) if scale != 1 else icon
            for x, y, score in search(image, variant, coverage):
                if coverage is not None and not coverage[y:y + h, x:x + w].all():
                    continue
                candidates.append({"type": kind, "label": label, "x": x + w // 2, "y": y + h // 2,
                                       "rect": [x, y, w, h], "confidence": score, "template": key,
                                       "template_scale": round(float(scale), 3)})
    # Highest-confidence exemplar wins at the same position. Flag near-ties
    # between different types for review instead of publishing a guessed type.
    grouped = []
    for p in sorted(candidates, key=lambda candidate: -candidate["confidence"]):
        group = next((group for group in grouped if _same_location(group[0], p)), None)
        if group is None:
            grouped.append([p])
        else:
            group.append(p)
    points, ambiguous = [], []
    for group in grouped:
        best = group[0]
        types = sorted({p["type"] for p in group if best["confidence"] - p["confidence"] <= 0.02})
        if len(types) > 1:
            ambiguous.append({"x": best["x"], "y": best["y"], "types": types})
        else:
            points.append(best)
    counts = Counter()
    points.sort(key=lambda point: (point["type"], point["y"], point["x"]))
    for p in points:
        counts[p["type"]] += 1
        p["id"] = f'{p["type"]}-{counts[p["type"]]}'
        p["confidence"] = round(p["confidence"], 4)
    status = "unconfigured"
    if categories:
        status = "matched" if points else "no_matches"
    return _draw_labels(image, points), {
        "status": status, "width": image.shape[1], "height": image.shape[0],
        "coordinate_system": "native map image pixels from top left, x right, y down", "categories": categories,
        "point_anchor": "center of the matched icon rectangle", "calibrations": calibrations,
        "points": points, "ambiguous": ambiguous,
    }


def main():
    parser = argparse.ArgumentParser(description="从游戏实拍地图中选取点位图标，添加到个人识别样本库")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add")
    add.add_argument("--map", required=True, type=Path)
    add.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    add.add_argument("--type", required=True, help="类别代号，例如 teleport")
    add.add_argument("--label", required=True, help="类别名称，例如 传送点")
    add.add_argument("--box", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    add.add_argument("--detail-image", type=Path, help="人工确认此类别时查看的详情截图，记录文件名和摘要")
    add.add_argument("--client-frame", action="store_true", help="输入为游戏客户区实拍，同时排除界面遮挡")
    args = parser.parse_args()
    try:
        raw = _read_png(args.map, cv2.IMREAD_UNCHANGED)
        if raw.ndim != 3 or raw.shape[2] not in (3, 4) or raw.dtype != np.uint8:
            raise ValueError("输入需要是 8 位彩色地图或客户区截图")
        image = np.ascontiguousarray(raw[:, :, :3])
        valid = raw[:, :, 3] == 255 if raw.shape[2] == 4 else None
        if args.client_frame:
            from .mask import map_content_mask

            content = np.asarray(map_content_mask(image.shape, frame=image), dtype=bool)
            valid = content if valid is None else valid & content
        path = save_example(image, args.catalog, args.type, args.label, args.box or _select_icon(image),
                            coverage=valid, detail_image=args.detail_image, source_name=args.map.name)
    except (ValueError, OSError, cv2.error) as exc:
        parser.exit(1, f"{exc}\n")
    print(path)


if __name__ == "__main__":
    main()
