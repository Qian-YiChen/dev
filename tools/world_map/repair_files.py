"""Select and replace native pixels in a completed map capture."""

import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from .__main__ import _boundary_coverage, write_json, write_png


@dataclass
class RepairSelection:
    source: Path
    reference: np.ndarray
    target: np.ndarray
    report: dict
    crop: tuple | None
    original_channels: int


def _read_png(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"需要原生尺寸的 8 位彩色 PNG：{path}")
    return image


def _erased_pixels(edited, reference, valid):
    if edited.shape != (*valid.shape, 4):
        raise ValueError("擦除副本必须与地图同宽高，并保留透明通道。")
    erased = np.zeros(valid.shape, bool)
    # Check the unchanged terrain too: a shifted same-size PNG would select the wrong map coordinates.
    for top in range(0, valid.shape[0], 128):
        rows = slice(top, top + 128)
        inside = valid[rows] != 0
        opaque = edited[rows, :, 3] == 255
        retained = inside & opaque
        if not np.array_equal(edited[rows, :, :3][retained], reference[rows, :, :3][retained]):
            raise ValueError("未擦除的像素与成品不一致，请从原图复制，保留尺寸、位置和色彩。")
        erased[rows] = inside & ~opaque
    return erased


def read_repair(source, *, edited=None, rect=None, map_rect=None):
    """Read a finished map and select the target in full-map native coordinates."""
    if sum(value is not None for value in (edited, rect, map_rect)) != 1:
        raise ValueError("请选择一个擦除后的地图副本，或指定一个矩形选区。")
    source = Path(source).resolve()
    report = json.loads((source / "capture.json").read_text(encoding="utf-8"))
    scope = report.get("scope")
    if (report.get("status") != "complete" or scope not in ("red_boundary", "camera_rectangle")
            or report.get("map_content") != "clean" or report.get("zoom_verified_each_frame") is not True
            or report.get("landmark_layers", {}).get("all_off") is not True):
        raise ValueError("局部补拍需要已完成的、全部地标关闭的最大倍率地图。")
    reference = _read_png(source / "map.png")
    h, w, channels = reference.shape
    if report.get("size") != [w, h]:
        raise ValueError("成品画布尺寸与采集记录不符。")
    origin = report.get("origin")
    if not isinstance(origin, list) or len(origin) != 2 or any(type(v) is not int for v in origin):
        raise ValueError("成品缺少有效的原生画布坐标。")
    if channels == 3:
        reference = cv2.cvtColor(reference, cv2.COLOR_BGR2BGRA)
    covered = reference[:, :, 3] == 255
    crop = None
    if scope == "red_boundary":
        _, error, crop = _boundary_coverage(report.get("boundary"), covered, origin)
        if error:
            raise ValueError(error)
        x, y, polygon = crop
        ch, cw = polygon.shape
        cropped = np.s_[y:y + ch, x:x + cw]
        crop_record = {"file": "map-interior.png", "offset_in_map": [x, y], "size": [cw, ch]}
        if report.get("boundary_crop", crop_record) != crop_record:
            raise ValueError("圈内图偏移或尺寸与闭环多边形不一致。")
    else:
        from .mask import boundary_content_mask
        from .rectangle_scan import audit_rectangle_coverage
        from .scan import Viewport

        if rect is not None:
            raise ValueError("矩形成品请使用 --map-rect 选择完整地图上的坐标。")
        rectangle = report.get("rectangle")
        if not isinstance(rectangle, dict) or rectangle.get("phase") != "complete":
            raise ValueError("矩形采集缺少完成记录。")
        size = report.get("client_size")
        view = report.get("viewport")
        if (not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size)
                or not isinstance(view, dict) or set(view) != {"left", "right", "top", "bottom"}
                or any(type(v) is not int for v in view.values())):
            raise ValueError("矩形成品缺少有效的客户区尺寸和视口记录。")
        width, height = size
        viewport = Viewport(**view)
        if not (0 <= viewport.left < viewport.right <= width and 0 <= viewport.top < viewport.bottom <= height):
            raise ValueError("矩形成品记录的视口超出了原客户区。")
        mask = viewport.crop(boundary_content_mask((height, width)))
        if not mask.any():
            raise ValueError("矩形成品记录的视口缺少有效地图像素。")
        _, error = audit_rectangle_coverage(rectangle, covered, origin, mask)
        if error:
            raise ValueError(error)
    target = np.zeros((h, w), bool)
    if edited is not None:
        edit = _read_png(Path(edited))
        if edit.shape[:2] == (h, w):
            target[:] = _erased_pixels(edit, reference, covered)
        elif crop is not None and edit.shape[:2] == polygon.shape:
            target[cropped] = _erased_pixels(edit, reference[cropped], polygon)
        else:
            raise ValueError("擦除副本尺寸与来源地图不一致。")
    else:
        region, valid = (target, covered) if map_rect is not None else (target[cropped], polygon)
        if map_rect is not None:
            rect = map_rect
        if (len(rect) != 4 or any(type(v) is not int for v in rect) or min(rect[2:]) <= 0):
            raise ValueError("矩形需要四个整数 x y 宽 高，宽高必须为正。")
        rx, ry, rw, rh = rect
        area = np.s_[max(0, ry):max(0, ry + rh), max(0, rx):max(0, rx + rw)]
        region[area] = valid[area] != 0
    if not target.any():
        raise ValueError("选区没有需要补拍的已记录像素。")
    reference.flags.writeable = False
    target.flags.writeable = False
    return RepairSelection(source, reference, target, report, crop, channels)


def write_repair(selection, repaired, out, *, details=None, interior_copy=False):
    """Publish an uncropped native map atomically, replacing RGB only under the selection."""
    out = Path(out).resolve()
    if out.exists():
        raise ValueError("请选择全新输出目录，已有成品将保留。")
    if interior_copy and selection.crop is None:
        raise ValueError("--interior-copy 需要具有已闭合红线的底图。")
    if (repaired.dtype != np.uint8 or repaired.ndim != 3 or repaired.shape[2] not in (3, 4)
            or repaired.shape[:2] != selection.target.shape):
        raise ValueError("补拍结果尺寸或颜色格式与原图不符。")
    target = selection.target
    image = selection.reference.copy()
    for top in range(0, image.shape[0], 128):
        rows = slice(top, top + 128)
        mask = target[rows]
        if repaired.shape[2] == 4 and np.any(repaired[rows, :, 3][mask] != 255):
            raise ValueError("选区仍有未经补拍的透明像素。")
        np.copyto(image[rows, :, :3], repaired[rows, :, :3], where=mask[:, :, None])
    entry = {"source": str(selection.source), "selected_pixels": int(np.count_nonzero(target))}
    if details is not None:
        entry["capture"] = details
    report = dict(selection.report, repairs=[*selection.report.get("repairs", []), entry])
    report.pop("boundary_crop", None)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / f".{out.name}-{uuid4().hex}.tmp"
    stage.mkdir()
    try:
        write_png(stage / "map.png", image[:, :, :selection.original_channels])
        if interior_copy:
            x, y, polygon = selection.crop
            h, w = polygon.shape
            write_png(stage / "map-interior.png", cv2.copyTo(image[y:y + h, x:x + w], polygon))
            report["boundary_crop"] = {"file": "map-interior.png", "size": [w, h], "offset_in_map": [x, y]}
        write_json(stage / "capture.json", report)
        stage.rename(out)
    finally:
        if stage.exists():
            for filename in ("map.png", "map-interior.png", "capture.json"):
                (stage / filename).unlink(missing_ok=True)
            stage.rmdir()
    return out
